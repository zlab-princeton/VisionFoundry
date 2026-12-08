#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
god_engine_v8_resume_vllm.py - resumable v8 pipeline with local Qwen2.5-VL verifier via vLLM

Changes from v5:
- Image generation: Qwen-Image-2512 via vllm-omni (local, 2x L40)
- Image editing: Qwen-Image-Edit-2511 via vllm-omni (local, 2x L40)
- Text generation: GPT-5.2 (unchanged, external API)
- Verification: Qwen2.5-VL-3B-Instruct via local vLLM OpenAI-compatible server
- Embeddings: text-embedding-3-small (unchanged, external API)
- Resume: persists pool, shuffled combination pool, sampler position, and per-case metadata
  after each successful case. Re-run with the same output_dir to continue.

Architecture:
- Main process: orchestrator, API calls, thread pool
- T2I pipeline process: vllm-omni on GPUs 0,1 (tensor_parallel_size=2)
- Edit pipeline process: vllm-omni on GPUs 2,3 (tensor_parallel_size=2)
- Communication via multiprocessing.Queue (PIL images pickled)
"""

import os
import sys
import json
import time
import base64
import re
import io
import argparse
import atexit
import random
import copy
import hashlib
import traceback
import multiprocessing
import signal
import socket
import subprocess
import uuid
multiprocessing.set_start_method("spawn", force=True)
from typing import List, Tuple, Dict, Optional, Any, Union
from dataclasses import dataclass, asdict, field
from collections import Counter
from pathlib import Path
import threading
from urllib.parse import urlparse

import requests
import numpy as np
from openai import OpenAI
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

# ========================== Config & Constants ==========================
API_KEY = os.environ.get("VISIONFOUNDRY_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
API_BASE = os.environ.get("VISIONFOUNDRY_API_BASE", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))

API_KEY_2 = os.environ.get("VISIONFOUNDRY_API_KEY_2", os.environ.get("OPENAI_API_KEY", ""))
API_BASE_2 = os.environ.get("VISIONFOUNDRY_API_BASE_2", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))

API_KEY_4 = os.environ.get("VISIONFOUNDRY_API_KEY_4", os.environ.get("OPENAI_API_KEY", ""))
API_BASE_4 = os.environ.get("VISIONFOUNDRY_API_BASE_4", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))

MODEL_CHECK = os.environ.get("MMVP_MODEL_CHECK", "qwen2.5-vl-3b-instruct")
MODEL_TEXT = os.environ.get("MMVP_MODEL_TEXT", "gpt-5.2")

TIMEOUT = 60
RETRY_SLEEP = 8
NUM_SECONDS_TO_SLEEP = 10
MAX_ITEMS_PER_LLM_CALL = 50

DEFAULT_T2I_MODEL = "Qwen/Qwen-Image-2512"
DEFAULT_EDIT_MODEL = "Qwen/Qwen-Image-Edit-2511"
DEFAULT_VERIFIER_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_VERIFIER_SERVED_MODEL = "qwen2.5-vl-3b-instruct"
DEFAULT_CACHE_ROOT = os.environ.get("VISIONFOUNDRY_CACHE_ROOT", "./.cache/visionfoundry")

ASPECT_RATIOS = {
    "1:1": (1024, 1024),
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "4:3": (1024, 768),
    "3:4": (768, 1024),
    "3:2": (1024, 682),
    "2:3": (682, 1024),
}

DEFAULT_NEGATIVE_PROMPT = (
    "low resolution, low quality, deformed limbs, deformed fingers, "
    "oversaturated, wax figure, no facial details, overly smooth, "
    "AI-generated look, messy composition, blurry text, distorted text"
)

ATTENTION_BACKENDS = ("AUTO", "TORCH_SDPA", "FLASH_ATTN", "SAGE_ATTN")

# ========================== Data Models ==========================
@dataclass
class PoolConfig:
    objects: Optional[List[str]] = None
    attributes: Optional[List[str]] = None
    scenes: Optional[List[str]] = None
    styles: Optional[List[str]] = None
    custom_attributes: Dict[str, List[str]] = field(default_factory=dict)
    generate_missing: bool = True
    use_global_pool: Optional[str] = None

@dataclass
class TaskConfig:
    task_id: str
    description: str
    mode: str = "single"
    num_objects: int = 1
    num_images: int = 1
    multi_image_form: str = "story_chain"
    constraints: List[str] = field(default_factory=list)
    generation_style: str = "balanced"
    difficulty_levels: List[str] = field(default_factory=lambda: ["easy"])
    pool_size: int = 20
    pool_config: Optional[PoolConfig] = None

@dataclass
class Entity:
    object: Union[str, List[str]]
    attribute: Optional[str] = None
    scene: Optional[str] = None
    style: Optional[str] = None
    custom: Dict[str, str] = field(default_factory=dict)
    def to_dict(self):
        return asdict(self)

@dataclass
class ImagePromptSpec:
    index: int
    type: str
    prompt: str
    ref_image_index: Optional[int] = None

@dataclass
class MultiImageSpec:
    image_prompts: List[ImagePromptSpec]
    question: str
    answer: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    def to_dict(self):
        return {
            "image_prompts": [
                {"index": ip.index, "type": ip.type, "prompt": ip.prompt,
                 "ref_image_index": ip.ref_image_index}
                for ip in self.image_prompts
            ],
            "question": self.question,
            "answer": self.answer,
            "metadata": self.metadata
        }

# ========================== Utility Functions ==========================
def load_config_from_json(config_path: str) -> TaskConfig:
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg_dict = json.load(f)
    pool_dict = cfg_dict.get("pool_config", {})
    pool_config = PoolConfig(
        objects=pool_dict.get("objects"),
        attributes=pool_dict.get("attributes"),
        scenes=pool_dict.get("scenes"),
        styles=pool_dict.get("styles"),
        custom_attributes=pool_dict.get("custom_attributes", {}),
        generate_missing=pool_dict.get("generate_missing", True),
        use_global_pool=pool_dict.get("use_global_pool")
    )
    return TaskConfig(
        task_id=cfg_dict.get("task_id", "default"),
        description=cfg_dict.get("description", ""),
        mode=cfg_dict.get("mode", "single"),
        num_objects=cfg_dict.get("num_objects", 1),
        num_images=cfg_dict.get("num_images", 1),
        multi_image_form=cfg_dict.get("multi_image_form", "story_chain"),
        constraints=cfg_dict.get("constraints", []),
        generation_style=cfg_dict.get("generation_style", "balanced"),
        difficulty_levels=cfg_dict.get("difficulty_levels", ["easy"]),
        pool_config=pool_config
    )

def save_config_template(output_path: str):
    template = {
        "task_id": "spatial_understanding",
        "description": "Understanding spatial relationships between objects",
        "mode": "single", "num_objects": 1, "num_images": 1,
        "multi_image_form": "story_chain",
        "constraints": ["must involve spatial relations", "clear visual composition"],
        "generation_style": "balanced", "difficulty_levels": ["easy", "medium"],
        "pool_config": {
            "objects": ["red car", "blue building", "green tree"],
            "attributes": None, "scenes": ["urban street", "countryside"],
            "styles": ["photorealistic"],
            "custom_attributes": {
                "spatial_relations": ["left", "right", "above", "below", "in front of", "behind"],
                "depth_levels": ["close", "far", "medium distance"]
            },
            "generate_missing": True, "use_global_pool": None
        }
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(template, f, ensure_ascii=False, indent=2)
    print(f"Config template saved to: {output_path}")
    template_multi = {
        "task_id": "narrative_reasoning",
        "description": "Understanding narrative progression and object changes across images",
        "mode": "multi", "num_objects": 2, "num_images": 3,
        "multi_image_form": "story_chain",
        "constraints": ["must show clear narrative progression", "object transformations must be visible"],
        "generation_style": "balanced", "difficulty_levels": ["easy"],
        "pool_config": {
            "objects": ["car", "person", "building"],
            "attributes": None, "scenes": ["street", "park"],
            "styles": ["photorealistic"], "custom_attributes": {},
            "generate_missing": True, "use_global_pool": None
        }
    }
    template_multi_path = output_path.replace(".json", "_multi.json")
    with open(template_multi_path, 'w', encoding='utf-8') as f:
        json.dump(template_multi, f, ensure_ascii=False, indent=2)
    print(f"Config template (multi-image) saved to: {template_multi_path}")

def save_jsonl(lines: List[dict], path: str, lock=None):
    mode = 'a' if os.path.exists(path) else 'w'
    if lock:
        with lock:
            with open(path, mode, encoding='utf-8') as f:
                for obj in lines:
                    f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    else:
        with open(path, mode, encoding='utf-8') as f:
            for obj in lines:
                f.write(json.dumps(obj, ensure_ascii=False) + '\n')

def write_jsonl_atomic(lines: List[dict], path: str):
    tmp_path = f"{path}.tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp_path, 'w', encoding='utf-8') as f:
        for obj in lines:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    os.replace(tmp_path, path)

def write_json_atomic(obj: Any, path: str):
    tmp_path = f"{path}.tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)

def load_pool_config_from_file(path: str) -> PoolConfig:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return PoolConfig(
        objects=data.get("objects") or [],
        attributes=data.get("attributes") or [],
        scenes=data.get("scenes") or [],
        styles=data.get("styles") or [],
        custom_attributes=data.get("custom_attributes") or {},
        generate_missing=False
    )

def load_resume_state(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def _int_key_dict(data: Dict[str, Any]) -> Dict[int, Any]:
    result = {}
    for key, value in (data or {}).items():
        try:
            result[int(key)] = value
        except (TypeError, ValueError):
            continue
    return result

def result_dicts_from_state(state: Dict[str, Any]) -> Dict[str, Any]:
    results = state.get("results") or {}
    return {
        "triplets": _int_key_dict(results.get("triplets") or {}),
        "multi_specs": _int_key_dict(results.get("multi_specs") or {}),
        "paths": _int_key_dict(results.get("paths") or {}),
        "prompts": state.get("prompts") or [],
        "statements": state.get("statements") or []
    }

def _dedupe_records_by_qid(records: List[dict]) -> List[dict]:
    by_qid = {}
    for record in records:
        if not isinstance(record, dict) or "qid" not in record:
            continue
        by_qid[int(record["qid"])] = record
    return [by_qid[qid] for qid in sorted(by_qid)]

def save_resume_checkpoint(args, task_config: TaskConfig, pool_sampler: "PoolSampler",
                           result_dicts: Dict[str, Any], state_path: str):
    result_dicts["prompts"] = _dedupe_records_by_qid(result_dicts.get("prompts", []))
    result_dicts["statements"] = _dedupe_records_by_qid(result_dicts.get("statements", []))

    triplets_to_use = (result_dicts["multi_specs"] if task_config.mode == "multi"
                       else result_dicts["triplets"])
    completed_ids = sorted(int(qid) for qid in triplets_to_use.keys())

    state = {
        "version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "target_num": args.num,
        "mode": task_config.mode,
        "task_id": task_config.task_id,
        "sampler_pos": pool_sampler.current_pos,
        "completed_ids": completed_ids,
        "results": {
            "triplets": {str(k): v for k, v in result_dicts["triplets"].items()},
            "multi_specs": {str(k): v for k, v in result_dicts["multi_specs"].items()},
            "paths": {str(k): v for k, v in result_dicts["paths"].items()}
        },
        "prompts": result_dicts["prompts"],
        "statements": result_dicts["statements"]
    }
    write_json_atomic(state, state_path)
    write_jsonl_atomic(result_dicts["prompts"],
                       os.path.join(args.output_dir, args.prompts_output))
    write_jsonl_atomic(result_dicts["statements"],
                       os.path.join(args.output_dir, args.statements_output))
    build_annotations(
        completed_ids,
        result_dicts["paths"],
        triplets_to_use,
        os.path.join(args.output_dir, args.annotation_output),
        mode=task_config.mode
    )

def md5_text(s: str) -> str:
    return hashlib.md5(s.encode('utf-8')).hexdigest()

def get_aspect_dimensions(aspect_ratio: str) -> Tuple[int, int]:
    if aspect_ratio in ASPECT_RATIOS:
        return ASPECT_RATIOS[aspect_ratio]
    print(f"Warning: Unknown aspect ratio '{aspect_ratio}', using 1:1")
    return ASPECT_RATIOS["1:1"]

def _gpu_count(gpu_ids: str) -> int:
    return len([gpu_id for gpu_id in gpu_ids.split(",") if gpu_id.strip()])

def _build_cache_config(cache_backend: Optional[str]) -> Optional[Dict[str, Any]]:
    if cache_backend == "cache_dit":
        return {
            "Fn_compute_blocks": 1,
            "Bn_compute_blocks": 0,
            "max_warmup_steps": 4,
            "residual_diff_threshold": 0.24,
            "max_continuous_cached_steps": 3,
            "enable_taylorseer": False,
            "taylorseer_order": 1,
            "scm_steps_mask_policy": None,
            "scm_steps_policy": "dynamic",
        }
    if cache_backend == "tea_cache":
        return {"rel_l1_thresh": 0.2}
    return None

def _configure_vllm_child_runtime(attention_backend: str,
                                  cuda_alloc_conf: Optional[str]) -> None:
    if attention_backend and attention_backend != "AUTO":
        os.environ["DIFFUSION_ATTENTION_BACKEND"] = attention_backend
    else:
        os.environ.pop("DIFFUSION_ATTENTION_BACKEND", None)

    if cuda_alloc_conf:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = cuda_alloc_conf
    else:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

def _make_parallel_config(gpu_ids: str,
                          tensor_parallel_size: int,
                          ulysses_degree: int,
                          ring_degree: int,
                          cfg_parallel_size: int,
                          vae_patch_parallel_size: int):
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    tp_size = tensor_parallel_size or _gpu_count(gpu_ids)
    return DiffusionParallelConfig(
        tensor_parallel_size=tp_size,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        cfg_parallel_size=cfg_parallel_size,
        vae_patch_parallel_size=vae_patch_parallel_size,
    )

# ========================== vllm-omni Pipeline Workers ==========================
def _t2i_pipeline_worker(model_path: str, gpu_ids: str,
                         request_queue: multiprocessing.Queue,
                         response_queue: multiprocessing.Queue,
                         num_inference_steps: int, cfg_scale: float,
                         negative_prompt: str,
                         cache_backend: Optional[str] = None,
                         tensor_parallel_size: int = 0,
                         ulysses_degree: int = 1,
                         ring_degree: int = 1,
                         cfg_parallel_size: int = 1,
                         vae_patch_parallel_size: int = 1,
                         enable_cpu_offload: bool = False,
                         enable_layerwise_offload: bool = False,
                         vae_use_slicing: bool = False,
                         vae_use_tiling: bool = False,
                         enforce_eager: bool = True,
                         attention_backend: str = "TORCH_SDPA",
                         cuda_alloc_conf: Optional[str] = None,
                         init_timeout: int = 3600):
    """Text-to-Image pipeline worker process. Runs on specified GPUs."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
    _configure_vllm_child_runtime(attention_backend, cuda_alloc_conf)

    try:
        from vllm_omni.entrypoints.omni import Omni
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        import torch

        print(f"[T2I Worker] Starting on GPUs {gpu_ids}...")
        parallel_config = _make_parallel_config(
            gpu_ids, tensor_parallel_size, ulysses_degree, ring_degree,
            cfg_parallel_size, vae_patch_parallel_size
        )
        omni_kwargs = dict(
            model=model_path,
            mode="text-to-image",
            parallel_config=parallel_config,
            enforce_eager=enforce_eager,
            init_timeout=init_timeout,
            enable_cpu_offload=enable_cpu_offload,
            enable_layerwise_offload=enable_layerwise_offload,
            vae_use_slicing=vae_use_slicing,
            vae_use_tiling=vae_use_tiling,
        )
        if cache_backend:
            omni_kwargs["cache_backend"] = cache_backend
            omni_kwargs["cache_config"] = _build_cache_config(cache_backend)
            print(f"[T2I Worker] Cache backend: {cache_backend}")
        print(f"[T2I Worker] Parallel config: {parallel_config}")
        print(f"[T2I Worker] Attention backend: {os.environ.get('DIFFUSION_ATTENTION_BACKEND', 'AUTO')}")
        print(f"[T2I Worker] CPU offload: {enable_cpu_offload} | Layerwise offload: {enable_layerwise_offload}")
        omni = Omni(**omni_kwargs)
        print(f"[T2I Worker] Ready.")
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        response_queue.put({"error": err})
        return

    while True:
        msg = request_queue.get()
        if msg is None:
            break
        request_id = msg.get("request_id")
        try:
            prompt = msg["prompt"]
            neg = msg.get("negative_prompt", negative_prompt)
            w, h = msg.get("width", 1024), msg.get("height", 1024)
            seed = msg.get("seed", random.randint(0, 2**32 - 1))
            steps = msg.get("num_inference_steps", num_inference_steps)
            cfg = msg.get("cfg_scale", cfg_scale)

            generator = torch.Generator(device="cuda").manual_seed(seed)
            outputs = omni.generate(
                {"prompt": prompt, "negative_prompt": neg},
                OmniDiffusionSamplingParams(
                    height=h, width=w,
                    generator=generator,
                    true_cfg_scale=cfg,
                    guidance_scale=1.0,
                    num_inference_steps=steps,
                    num_outputs_per_prompt=1,
                ),
            )
            image = outputs[0].request_output.images[0]
            response_queue.put({"request_id": request_id, "image": image})
        except Exception as e:
            response_queue.put({"request_id": request_id, "error": str(e)})

def _edit_pipeline_worker(model_path: str, gpu_ids: str,
                          request_queue: multiprocessing.Queue,
                          response_queue: multiprocessing.Queue,
                          num_inference_steps: int, cfg_scale: float,
                          negative_prompt: str,
                          cache_backend: Optional[str] = None,
                          tensor_parallel_size: int = 0,
                          ulysses_degree: int = 1,
                          ring_degree: int = 1,
                          cfg_parallel_size: int = 1,
                          vae_patch_parallel_size: int = 1,
                          enable_cpu_offload: bool = False,
                          enable_layerwise_offload: bool = False,
                          vae_use_slicing: bool = False,
                          vae_use_tiling: bool = False,
                          enforce_eager: bool = True,
                          attention_backend: str = "TORCH_SDPA",
                          cuda_alloc_conf: Optional[str] = None,
                          init_timeout: int = 3600):
    """Image Editing pipeline worker process. Runs on specified GPUs."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
    _configure_vllm_child_runtime(attention_backend, cuda_alloc_conf)

    try:
        from vllm_omni.entrypoints.omni import Omni
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        import torch

        print(f"[Edit Worker] Starting on GPUs {gpu_ids}...")
        parallel_config = _make_parallel_config(
            gpu_ids, tensor_parallel_size, ulysses_degree, ring_degree,
            cfg_parallel_size, vae_patch_parallel_size
        )
        omni_kwargs = dict(
            model=model_path,
            parallel_config=parallel_config,
            enforce_eager=enforce_eager,
            init_timeout=init_timeout,
            enable_cpu_offload=enable_cpu_offload,
            enable_layerwise_offload=enable_layerwise_offload,
            vae_use_slicing=vae_use_slicing,
            vae_use_tiling=vae_use_tiling,
        )
        if cache_backend:
            omni_kwargs["cache_backend"] = cache_backend
            omni_kwargs["cache_config"] = _build_cache_config(cache_backend)
            print(f"[Edit Worker] Cache backend: {cache_backend}")
        print(f"[Edit Worker] Parallel config: {parallel_config}")
        print(f"[Edit Worker] Attention backend: {os.environ.get('DIFFUSION_ATTENTION_BACKEND', 'AUTO')}")
        print(f"[Edit Worker] CPU offload: {enable_cpu_offload} | Layerwise offload: {enable_layerwise_offload}")
        omni = Omni(**omni_kwargs)
        print(f"[Edit Worker] Ready.")
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        response_queue.put({"error": err})
        return

    while True:
        msg = request_queue.get()
        if msg is None:
            break
        request_id = msg.get("request_id")
        try:
            prompt = msg["prompt"]
            image = msg["image"]
            neg = msg.get("negative_prompt", negative_prompt)
            w, h = msg.get("width", image.width), msg.get("height", image.height)
            seed = msg.get("seed", random.randint(0, 2**32 - 1))
            steps = msg.get("num_inference_steps", num_inference_steps)
            cfg = msg.get("cfg_scale", cfg_scale)

            generator = torch.Generator(device="cuda").manual_seed(seed)
            outputs = omni.generate(
                {"prompt": prompt, "negative_prompt": neg,
                 "multi_modal_data": {"image": image}},
                OmniDiffusionSamplingParams(
                    height=h, width=w,
                    generator=generator,
                    true_cfg_scale=cfg,
                    guidance_scale=1.0,
                    num_inference_steps=steps,
                    num_outputs_per_prompt=1,
                ),
            )
            result_image = outputs[0].request_output.images[0]
            response_queue.put({"request_id": request_id, "image": result_image})
        except Exception as e:
            response_queue.put({"request_id": request_id, "error": str(e)})

# ========================== Pipeline Client Functions ==========================
class PipelineResponseRouter:
    """Route pipeline responses to concurrent callers without mixing images."""
    def __init__(self, response_queue: multiprocessing.Queue, name: str):
        self.response_queue = response_queue
        self.name = name
        self.condition = threading.Condition()
        self.responses: Dict[str, Dict[str, Any]] = {}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            response = self.response_queue.get()
            if response is None:
                return
            request_id = response.get("request_id")
            if request_id is None:
                print(f"[{self.name} response router] Ignoring response without request_id")
                continue
            with self.condition:
                self.responses[request_id] = response
                self.condition.notify_all()

    def get(self, request_id: str, timeout: int) -> Dict[str, Any]:
        deadline = time.time() + timeout
        with self.condition:
            while request_id not in self.responses:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for {self.name} response {request_id}"
                    )
                self.condition.wait(timeout=remaining)
            return self.responses.pop(request_id)

    def close(self):
        self.response_queue.put(None)
        self.thread.join(timeout=5)


class RoundRobinRequestDispatcher:
    """Distribute T2I requests across multiple pipeline request queues."""
    def __init__(self, request_queues: List[multiprocessing.Queue], name: str):
        if not request_queues:
            raise ValueError(f"{name} dispatcher needs at least one queue")
        self.request_queues = request_queues
        self.name = name
        self._idx = 0
        self._lock = threading.Lock()

    def put(self, msg: Optional[Dict[str, Any]]) -> None:
        if msg is None:
            for queue in self.request_queues:
                queue.put(None)
            return
        with self._lock:
            queue = self.request_queues[self._idx % len(self.request_queues)]
            self._idx += 1
        queue.put(msg)


def _split_gpu_groups(gpu_spec: str) -> List[str]:
    """Split `0,1;2,3` into worker GPU groups while keeping `0,1` compatible."""
    groups = [part.strip() for part in str(gpu_spec).split(";") if part.strip()]
    return groups or [str(gpu_spec).strip()]


def generate_image(prompt: str,
                   request_queue: multiprocessing.Queue,
                   response_router: PipelineResponseRouter,
                   negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
                   width: int = 1024, height: int = 1024,
                   max_retries: int = 3) -> Optional[Image.Image]:
    """Send text-to-image request to the T2I pipeline worker."""
    for attempt in range(1, max_retries + 1):
        try:
            request_id = f"t2i-{uuid.uuid4().hex}"
            request_queue.put({
                "request_id": request_id,
                "prompt": prompt, "negative_prompt": negative_prompt,
                "width": width, "height": height,
            })
            resp = response_router.get(request_id, timeout=600)
            if "error" in resp:
                print(f"[generate_image] Attempt {attempt} error: {resp['error']}")
                if attempt == max_retries:
                    return None
                time.sleep(RETRY_SLEEP)
                continue
            return resp["image"]
        except Exception as e:
            print(f"[generate_image] Attempt {attempt} failed: {e}")
            if attempt == max_retries:
                return None
            time.sleep(RETRY_SLEEP)
    return None

def edit_image(input_image: Image.Image, edit_prompt: str,
               request_queue: multiprocessing.Queue,
               response_router: PipelineResponseRouter,
               negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
               width: Optional[int] = None,
               height: Optional[int] = None,
               max_retries: int = 3) -> Optional[Image.Image]:
    """Send image editing request to the edit pipeline worker."""
    for attempt in range(1, max_retries + 1):
        try:
            request_id = f"edit-{uuid.uuid4().hex}"
            request_queue.put({
                "request_id": request_id,
                "prompt": edit_prompt, "image": input_image,
                "negative_prompt": negative_prompt,
                "width": width or input_image.width,
                "height": height or input_image.height,
            })
            resp = response_router.get(request_id, timeout=600)
            if "error" in resp:
                print(f"[edit_image] Attempt {attempt} error: {resp['error']}")
                if attempt == max_retries:
                    return None
                time.sleep(RETRY_SLEEP)
                continue
            return resp["image"]
        except Exception as e:
            print(f"[edit_image] Attempt {attempt} failed: {e}")
            if attempt == max_retries:
                return None
            time.sleep(RETRY_SLEEP)
    return None

# ========================== Image Conversion & API Helpers ==========================
def pil_to_data_uri(pil_image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    pil_image.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"

def _check_api_error_and_handle(resp):
    try:
        raw = resp.model_dump()
    except Exception:
        try:
            raw = resp.to_dict()
        except Exception:
            raw = None
    if isinstance(raw, dict) and raw.get('error'):
        err = raw['error']
        code = err.get('code', '')
        msg = err.get('message', str(err))
        if code == 'channel_rpm_limit_exceeded' or '负载已饱和' in msg:
            print(f"API RPM limit: {code}. Sleeping {NUM_SECONDS_TO_SLEEP}s")
            time.sleep(NUM_SECONDS_TO_SLEEP)
            return 'retry'
        raise RuntimeError(f"API error: {code} - {msg}")
    return raw

def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])

def _api_root_from_base_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid verifier base URL: {base_url}")
    return f"{parsed.scheme}://{parsed.netloc}"

def _wait_for_vllm_server(base_url: str, timeout: int,
                          process: Optional[subprocess.Popen] = None) -> None:
    root_url = _api_root_from_base_url(base_url)
    health_url = f"{root_url}/health"
    models_url = f"{base_url.rstrip('/')}/models"
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Verifier vLLM server exited early with code {process.returncode}"
            )
        try:
            resp = requests.get(health_url, timeout=5)
            if resp.status_code == 200:
                models_resp = requests.get(models_url, timeout=10)
                if models_resp.status_code == 200:
                    return
                last_error = f"models endpoint HTTP {models_resp.status_code}"
            else:
                last_error = f"health HTTP {resp.status_code}"
        except Exception as e:
            last_error = str(e)
        time.sleep(5)
    raise TimeoutError(
        f"Timed out waiting for verifier vLLM server at {base_url}: {last_error}"
    )

def start_local_vllm_verifier(args) -> Tuple[Optional[subprocess.Popen], str]:
    """Start a local vLLM OpenAI-compatible server for Qwen2.5-VL verification."""
    if args.verifier_base_url:
        base_url = args.verifier_base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        print(f"Using existing verifier endpoint: {base_url}")
        _wait_for_vllm_server(base_url, args.verifier_startup_timeout)
        return None, base_url

    if args.no_start_verifier:
        if args.verifier_port == 0:
            raise ValueError("--verifier_port must be non-zero with --no_start_verifier")
        base_url = f"http://{args.verifier_host}:{args.verifier_port}/v1"
        print(f"Verifier auto-start disabled; using endpoint: {base_url}")
        _wait_for_vllm_server(base_url, args.verifier_startup_timeout)
        return None, base_url

    port = args.verifier_port or _find_free_port(args.verifier_host)
    tp_size = args.verifier_tensor_parallel_size or _gpu_count(args.verifier_gpus)
    base_url = f"http://{args.verifier_host}:{port}/v1"
    log_path = args.verifier_log_path or os.path.join(
        args.output_dir, "vllm_verifier_qwen25vl.log"
    )
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.verifier_model,
        "--served-model-name", args.verifier_served_model_name,
        "--host", args.verifier_host,
        "--port", str(port),
        "--dtype", args.verifier_dtype,
        "--tensor-parallel-size", str(tp_size),
        "--gpu-memory-utilization", str(args.verifier_gpu_memory_utilization),
        "--max-model-len", str(args.verifier_max_model_len),
        "--max-num-seqs", str(args.verifier_max_num_seqs),
        "--limit-mm-per-prompt", json.dumps({"image": args.verifier_max_images}),
        "--enforce-eager",
    ]
    if args.verifier_trust_remote_code:
        cmd.append("--trust-remote-code")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.verifier_gpus
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    cache_root = os.path.join(args.cache_root, "verifier")
    os.makedirs(cache_root, exist_ok=True)
    env["HOME"] = os.path.join(cache_root, "home")
    env["XDG_CACHE_HOME"] = os.path.join(cache_root, "xdg")
    env["HF_HOME"] = os.path.join(args.cache_root, "hf")
    env["HUGGINGFACE_HUB_CACHE"] = os.path.join(args.cache_root, "hf", "hub")
    env["TRANSFORMERS_CACHE"] = os.path.join(args.cache_root, "hf", "transformers")
    env["TORCH_HOME"] = os.path.join(args.cache_root, "torch")
    env["TRITON_CACHE_DIR"] = os.path.join(args.cache_root, "triton")
    env["FLASHINFER_WORKSPACE_BASE"] = os.path.join(args.cache_root, "flashinfer")
    env["FLASHINFER_CUBIN_DIR"] = os.path.join(args.cache_root, "flashinfer", "cubins")
    env["FLASHINFER_DISABLE_VERSION_CHECK"] = "1"
    for key in ("HOME", "XDG_CACHE_HOME", "HF_HOME", "HUGGINGFACE_HUB_CACHE",
                "TRANSFORMERS_CACHE", "TORCH_HOME", "TRITON_CACHE_DIR",
                "FLASHINFER_WORKSPACE_BASE", "FLASHINFER_CUBIN_DIR"):
        os.makedirs(env[key], exist_ok=True)
    shim_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "vllm_no_flash_attn_sitecustomize")
    env["PYTHONPATH"] = (
        shim_path if not env.get("PYTHONPATH")
        else f"{shim_path}{os.pathsep}{env['PYTHONPATH']}"
    )

    print(f"Starting local verifier vLLM server: {args.verifier_model}")
    print(f"Verifier GPUs: {args.verifier_gpus} | TP={tp_size} | URL={base_url}")
    print(f"Verifier log: {log_path}")
    log_f = open(log_path, "a", buffering=1)
    process = subprocess.Popen(
        cmd, stdout=log_f, stderr=subprocess.STDOUT,
        env=env, start_new_session=True
    )
    log_f.close()
    atexit.register(stop_local_vllm_verifier, process)
    try:
        _wait_for_vllm_server(base_url, args.verifier_startup_timeout, process)
    except Exception:
        stop_local_vllm_verifier(process)
        raise
    print("Verifier vLLM server ready")
    return process, base_url

def stop_local_vllm_verifier(process: Optional[subprocess.Popen]) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except Exception:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except Exception:
            pass

# ========================== Verification & Statement Generation ==========================
def check_image_consistency(statement: str, pil_image: Image.Image,
                            client: OpenAI, model: str = MODEL_CHECK,
                            max_retries: int = 3) -> bool:
    """Check if image matches statement using local Qwen2.5-VL via vLLM."""
    try:
        b64_image = pil_to_data_uri(pil_image)
        system_prompt = (
            "You are an image verification assistant. Decide if an image matches the "
            "statement overall, ignoring minor details. "
            "ANSWER WITH EXACTLY ONE LINE: 'Answer: YES' or 'Answer: NO'"
        )
        user_content = [
            {"type": "text", "text": f"Statement: '{statement}'\n\nDoes this image match?"},
            {"type": "image_url", "image_url": {"url": b64_image}}
        ]
        def parse_answer(text: str) -> Optional[str]:
            matches = re.findall(r'(?:Answer\s*:\s*)?\b(YES|NO)\b', text, flags=re.IGNORECASE)
            if matches:
                return matches[-1].lower()
            return None
        for attempt in range(1, max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    max_tokens=64, temperature=0.0
                )
                content = response.choices[0].message.content.strip()
                answer = parse_answer(content)
                return answer == "yes"
            except Exception as e:
                if attempt == max_retries:
                    raise
                time.sleep(RETRY_SLEEP)
    except Exception as e:
        print(f"check_image_consistency error: {e}")
        return False

def verify_multi_image_consistency(statement: str, pil_images: List[Image.Image],
                                   client: OpenAI, model: str = MODEL_CHECK,
                                   max_retries: int = 3) -> bool:
    """Multi-image joint verification using local Qwen2.5-VL via vLLM."""
    try:
        image_contents = []
        for i, pil_img in enumerate(pil_images):
            b64_image = pil_to_data_uri(pil_img)
            image_contents.append({"type": "text", "text": f"[Image {i}]"})
            image_contents.append({"type": "image_url", "image_url": {"url": b64_image}})

        system_prompt = (
            "You are a multi-image verification assistant. "
            "Examine ALL images together as a unified visual context. "
            "Decide if the images collectively support the given statement. "
            "ANSWER WITH EXACTLY ONE LINE: 'Answer: YES' or 'Answer: NO'"
        )
        image_contents.append({
            "type": "text",
            "text": f"Statement to verify: '{statement}'\n\nDo these images collectively support this statement?"
        })
        def parse_answer(text: str) -> Optional[str]:
            matches = re.findall(r'(?:Answer\s*:\s*)?\b(YES|NO)\b', text, flags=re.IGNORECASE)
            if matches:
                return matches[-1].lower()
            return None
        for attempt in range(1, max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": image_contents}
                    ],
                    max_tokens=64, temperature=0.0
                )
                content = response.choices[0].message.content.strip()
                answer = parse_answer(content)
                return answer == "yes"
            except Exception as e:
                if attempt == max_retries:
                    raise
                time.sleep(RETRY_SLEEP)
    except Exception as e:
        print(f"verify_multi_image_consistency error: {e}")
        return False

def generate_statement_from_qa(question: str, answer: str, client: OpenAI) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL_TEXT,
            messages=[
                {"role": "system", "content": "Rewrite question+answer into ONE concise sentence. Output only the sentence."},
                {"role": "user", "content": f"Q: {question}\nA: {answer}"}
            ],
            temperature=0.0, max_tokens=200
        )
        s = resp.choices[0].message.content.strip().split('\n')[0]
        if not s.endswith('.'):
            s += '.'
        return s
    except Exception as e:
        print(f"Statement gen failed: {e}")
        return f"The answer to '{question}' is {answer}."

# ========================== Embedding & Dedup ==========================
def get_embeddings(texts: List[str], client: OpenAI,
                   model: str = "text-embedding-3-small") -> List[List[float]]:
    if not texts:
        return []
    try:
        response = client.embeddings.create(model=model, input=texts)
        return [item.embedding for item in response.data]
    except Exception as e:
        print(f"Error getting embeddings: {e}")
        return []

def deduplicate_with_embedding(items: List[str], client: OpenAI,
                               threshold: float = 0.95) -> List[str]:
    if not items or len(items) <= 1:
        return items
    embeddings = get_embeddings(items, client)
    if not embeddings or len(embeddings) != len(items):
        print(f"Warning: Failed to get embeddings. Skipping deduplication.")
        return items
    unique_indices = [0]
    embeddings = np.array(embeddings)
    for i in range(1, len(embeddings)):
        is_duplicate = False
        for j in unique_indices:
            similarity = np.dot(embeddings[i], embeddings[j]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]) + 1e-10
            )
            if similarity > threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_indices.append(i)
    unique_items = [items[i] for i in unique_indices]
    print(f"  Dedup: {len(items)} -> {len(unique_items)} (removed {len(items) - len(unique_items)})")
    return unique_items

# ========================== Pool Building ==========================
def build_adaptive_pool(task_config: TaskConfig, client: OpenAI,
                        objects_size: int = 20, attributes_size: int = 20,
                        scenes_size: int = 20, styles_size: int = 20,
                        max_items_per_call: int = MAX_ITEMS_PER_LLM_CALL,
                        llm_decide_attr_size: bool = False) -> PoolConfig:
    pool_cfg = task_config.pool_config
    if pool_cfg is None:
        pool_cfg = PoolConfig()
    if pool_cfg.use_global_pool and os.path.exists(pool_cfg.use_global_pool):
        print(f"Loading global pool from: {pool_cfg.use_global_pool}")
        with open(pool_cfg.use_global_pool, 'r', encoding='utf-8') as f:
            global_pool = json.load(f)
        if pool_cfg.objects is None:
            pool_cfg.objects = global_pool.get("objects", [])
        if pool_cfg.attributes is None:
            pool_cfg.attributes = global_pool.get("attributes", [])
        if pool_cfg.scenes is None:
            pool_cfg.scenes = global_pool.get("scenes", [])
        if pool_cfg.styles is None:
            pool_cfg.styles = global_pool.get("styles", [])
    if llm_decide_attr_size and pool_cfg.attributes is None:
        print("Using LLM to estimate optimal attribute pool size...")
        attributes_size = estimate_attribute_size_with_llm(task_config, client)
    if pool_cfg.generate_missing:
        categories_to_generate = []
        if pool_cfg.objects is None:
            categories_to_generate.append(("objects", "main objects", objects_size))
        if pool_cfg.attributes is None:
            categories_to_generate.append(("attributes", "visual attributes", attributes_size))
        if pool_cfg.scenes is None:
            categories_to_generate.append(("scenes", "background scenes", scenes_size))
        if pool_cfg.styles is None:
            categories_to_generate.append(("styles", "artistic/realistic styles", styles_size))
        if categories_to_generate:
            print(f"Generating missing pool lists for: {[c[0] for c in categories_to_generate]}")
            _generate_pool_lists_batch(task_config, categories_to_generate, pool_cfg,
                                       client, max_items_per_call)
    for custom_key, custom_list in pool_cfg.custom_attributes.items():
        if custom_list is None and pool_cfg.generate_missing:
            print(f"Generating custom attribute: {custom_key}")
            pool_cfg.custom_attributes[custom_key] = _generate_custom_attribute(
                task_config, custom_key, client
            )
    print(f"Pool ready: objects={len(pool_cfg.objects or [])} | attributes={len(pool_cfg.attributes or [])} "
          f"| scenes={len(pool_cfg.scenes or [])} | styles={len(pool_cfg.styles or [])} "
          f"| custom={list(pool_cfg.custom_attributes.keys())}")
    return pool_cfg

def _generate_pool_lists_batch(task_config: TaskConfig, categories: List[Tuple],
                               pool_cfg: PoolConfig, client: OpenAI,
                               max_items_per_call: int = MAX_ITEMS_PER_LLM_CALL):
    client_4 = OpenAI(api_key=API_KEY_4, base_url=API_BASE_4)
    for key, desc, target_count in categories:
        print(f"  Generating {key} (target: {target_count}, max per call: {max_items_per_call})")
        all_items = []
        batches_generated = 0
        while len(all_items) < target_count:
            remaining = target_count - len(all_items)
            items_to_generate = min(max_items_per_call, remaining)
            batches_generated += 1
            print(f"    Batch {batches_generated}: generating {items_to_generate} items...")
            prompt = (f"Generate {items_to_generate} diverse {desc} suitable for the task: "
                      f"'{task_config.description}'. Return ONLY a valid JSON array of strings, "
                      f"no markdown, no explanation.")
            for retry in range(3):
                try:
                    resp = client_4.chat.completions.create(
                        model=MODEL_TEXT,
                        messages=[
                            {"role": "system", "content": "You are a creative assistant. Output ONLY valid JSON array of strings."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=1.0, max_tokens=8000
                    )
                    txt = resp.choices[0].message.content.strip()
                    txt = txt.replace("```json", "").replace("```", "").strip()
                    batch_items = json.loads(txt)
                    if isinstance(batch_items, list) and len(batch_items) > 0:
                        batch_items = [str(x).strip() for x in batch_items if str(x).strip()]
                        print(f"      Generated {len(batch_items)} items")
                        if all_items:
                            combined = all_items + batch_items
                            print(f"      Before dedup: {len(combined)} items")
                            combined = deduplicate_with_embedding(combined, client_4, threshold=0.93)
                            print(f"      After dedup: {len(combined)} items")
                            all_items = combined
                        else:
                            all_items.extend(batch_items)
                        print(f"      Total: {len(all_items)}/{target_count}")
                        break
                    else:
                        raise ValueError("Invalid response format")
                except Exception as e:
                    print(f"      Failed (retry {retry}): {e}")
                    if retry < 2:
                        time.sleep(RETRY_SLEEP)
                    else:
                        print(f"      Exhausted retries for batch {batches_generated}")
        final_items = deduplicate_with_embedding(all_items, client_4, threshold=0.93)
        final_items = final_items[:target_count]
        if key == "objects":
            pool_cfg.objects = final_items
        elif key == "attributes":
            pool_cfg.attributes = final_items
        elif key == "scenes":
            pool_cfg.scenes = final_items
        elif key == "styles":
            pool_cfg.styles = final_items
        print(f"  Final {key}: {len(final_items)} items")

def estimate_attribute_size_with_llm(task_config: TaskConfig, client: OpenAI) -> int:
    prompt = f"""For the VQA task: "{task_config.description}"
Our data generation works by sampling: [object] x [attribute] x [scene] x [style].
Estimate how many DISTINCT attributes should be in the pool for optimal data diversity.
Focus on core attributes that commonly appear in benchmarks and reasonable variations.
Recommend a number between 5-50. Respond with ONLY a single number."""
    for retry in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL_TEXT,
                messages=[
                    {"role": "system", "content": "You are a data curation expert. Respond with ONLY a single integer number."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0, max_tokens=100
            )
            numbers = re.findall(r'\d+', resp.choices[0].message.content.strip())
            if numbers:
                estimated_size = max(10, min(50, int(numbers[0])))
                print(f"  LLM estimated attribute size: {estimated_size}")
                return estimated_size
        except Exception as e:
            print(f"Failed to estimate attribute size: {e}")
            if retry < 2:
                time.sleep(RETRY_SLEEP)
    print("  Failed to get LLM estimate, using default: 20")
    return 20

def _generate_custom_attribute(task_config: TaskConfig, attr_name: str,
                               client: OpenAI, count: int = 15) -> List[str]:
    prompt = (f"For the task '{task_config.description}', generate {count} diverse options "
              f"for '{attr_name}'. These should be specific, varied, and visually verifiable. "
              f"Return ONLY a valid JSON array of strings.")
    for retry in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL_TEXT,
                messages=[
                    {"role": "system", "content": "Output ONLY valid JSON array of strings."},
                    {"role": "user", "content": prompt}
                ],
                temperature=1.0, max_tokens=4000
            )
            txt = resp.choices[0].message.content.strip()
            txt = txt.replace("```json", "").replace("```", "").strip()
            lst = json.loads(txt)
            if isinstance(lst, list) and len(lst) > 0:
                return [str(x).strip() for x in lst if str(x).strip()]
        except Exception as e:
            print(f"Failed to generate {attr_name}: {e}")
            if retry < 2:
                time.sleep(RETRY_SLEEP)
    return []

# ========================== Entity Sampling ==========================
class PoolSampler:
    def __init__(self, combination_pool: List[Dict], pool_cfg: PoolConfig):
        self.pool = combination_pool
        self.available_indices = list(range(len(combination_pool)))
        self.current_pos = 0
        self.objects = pool_cfg.objects
        self.obj2idx = {o: i for i, o in enumerate(self.objects)}
        self.object_usage = [0] * len(self.objects)

    def _sample_object_min_reuse(self) -> str:
        min_u = min(self.object_usage)
        candidates = [i for i, u in enumerate(self.object_usage) if u == min_u]
        idx = random.choice(candidates)
        self.object_usage[idx] += 1
        return self.objects[idx]

    def sample(self, task_config: TaskConfig) -> Optional[Entity]:
        if self.current_pos >= len(self.available_indices):
            return None
        idx = self.available_indices[self.current_pos]
        self.current_pos += 1
        sel_combo = self.pool[idx]
        obj = sel_combo.get('object', '')
        if task_config.num_objects == 1 or not isinstance(obj, str):
            objects = obj
        else:
            objects_list = [obj]
            used = {obj}
            anchor_idx = self.obj2idx.get(obj)
            if anchor_idx is not None:
                self.object_usage[anchor_idx] += 1
            while len(objects_list) < task_config.num_objects:
                o = self._sample_object_min_reuse()
                if o not in used:
                    objects_list.append(o)
                    used.add(o)
            objects = objects_list
        return Entity(
            object=objects,
            attribute=sel_combo.get('attribute'),
            scene=sel_combo.get('scene'),
            style=sel_combo.get('style'),
            custom={k: v for k, v in sel_combo.items()
                    if k not in ['object', 'attribute', 'scene', 'style']}
        )

def build_combination_pool(pool_cfg: PoolConfig, task_config: TaskConfig) -> List[Dict]:
    import itertools
    dims = {}
    if pool_cfg.objects:
        dims['object'] = pool_cfg.objects
    if pool_cfg.attributes:
        dims['attribute'] = pool_cfg.attributes
    if pool_cfg.scenes:
        dims['scene'] = pool_cfg.scenes
    if pool_cfg.styles:
        dims['style'] = pool_cfg.styles
    for key, lst in pool_cfg.custom_attributes.items():
        if lst:
            dims[key] = lst
    if not dims:
        print("Warning: No pool dimensions found!")
        return []
    keys = list(dims.keys())
    values = list(dims.values())
    combinations = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    random.shuffle(combinations)
    print(f"Built combination pool: {len(combinations)} combinations from {len(dims)} dimensions")
    return combinations

# ========================== Case Generation Prompts ==========================
def build_generation_system_prompt(task_config: TaskConfig) -> str:
    base = f"""You are an expert VQA data creator for the task: "{task_config.task_id}"
Task description: {task_config.description}
"""
    if task_config.num_objects > 1:
        base += f"This task requires {task_config.num_objects} objects in the image with clear relationships.\n"
    if task_config.mode == "multi":
        base += f"MULTI-IMAGE MODE: Generate {task_config.num_images} interconnected images with a coherent story.\n"
    if "spatial" in task_config.task_id.lower() or any("spatial" in c.lower() for c in task_config.constraints):
        base += "SPATIAL FOCUS: The question MUST involve spatial relationships between objects.\n"
    if "color" in task_config.task_id.lower() or any("color" in c.lower() for c in task_config.constraints):
        base += "COLOR FOCUS: Object colors must be distinct, accurate, and central to the question.\n"
    base += f"""
CRITICAL RULES:
1. The answer-determining fact MUST be 100% visually verifiable from the final image.
2. Text prompt must explicitly describe content matching the correct answer.
3. Never rely on invisible properties.
4. Generate deterministic, unambiguous questions.

Constraints: {', '.join(task_config.constraints) if task_config.constraints else 'None'}

Return EXACTLY ONE JSON object with keys:
- "prompt": extremely detailed text-to-image prompt (English)
- "question": clear VQA question
- "answer": clear deterministic answer
- "metadata": {{"difficulty": "easy", "category": "{task_config.task_id}", "num_objects": {task_config.num_objects}}}
"""
    return base

def build_multi_image_system_prompt(task_config: TaskConfig) -> str:
    prompt = f"""You are an expert multi-image VQA data creator for task: "{task_config.task_id}"
Task description: {task_config.description}

MULTI-IMAGE CONTEXT:
- Number of images: {task_config.num_images}
- Multi-image form: {task_config.multi_image_form}
- You will design a visual narrative spanning {task_config.num_images} images
- ONE cross-image question that requires viewing all images
- ONE deterministic answer based on visual evidence across all images

MULTI-IMAGE FORM DEFINITIONS:
"""
    if task_config.multi_image_form == "multi_generate":
        prompt += """
  "multi_generate": ALL images are independently generated from scratch.
  - Each image stands alone visually but shares the same entity/scene context
  - Question must ask about something visible across all separate images
"""
    elif task_config.multi_image_form == "story_chain":
        prompt += f"""
  "story_chain": Image sequence forms a narrative progression.
  - Image 0: GENERATE from scratch (initial scene)
  - Image 1..{task_config.num_images-1}: EDIT from previous image (continuation/modification)
  - Question asks about narrative: "What changed?", "What happened next?", "Why is...different?"
  - Each edit must preserve previous content but add/modify for story progression
"""
    elif task_config.multi_image_form == "mixed":
        prompt += f"""
  "mixed": Mix of generation and editing.
  - Some images generated, some edited
  - Flexible narrative structure
  - You decide which images to generate vs edit based on story logic
"""
    prompt += f"""

ENTITY ROLE:
The entity (object, scene, style) provides semantic anchor across all images.
Use it to ensure visual consistency while the narrative progresses.

CONSTRAINTS:
{', '.join(task_config.constraints) if task_config.constraints else 'None'}

OUTPUT REQUIREMENTS:
Return EXACTLY ONE JSON object with structure:
{{
  "image_prompts": [
    {{
      "index": 0,
      "type": "generate" or "edit",
      "prompt": "<detailed text-to-image or editing prompt>",
      "ref_image_index": null or <if type="edit", index of source image>
    }},
    ... ({task_config.num_images} total entries)
  ],
  "question": "<ONE cross-image question>",
  "answer": "<ONE clear deterministic answer>",
  "metadata": {{
    "difficulty": "easy",
    "category": "{task_config.task_id}",
    "num_images": {task_config.num_images},
    "multi_image_form": "{task_config.multi_image_form}",
    "narrative_summary": "<brief description of story>"
  }}
}}

CRITICAL RULES FOR MULTI-IMAGE:
1. question MUST be answerable only by viewing ALL {task_config.num_images} images together
2. answer MUST be 100% visually verifiable from the image sequence
3. For "story_chain": each edit must reference previous image and show clear progression
4. Each image_prompt must be explicit and deterministic (no ambiguity)
5. Do NOT rely on external knowledge - everything must be visible in images
6. Ensure the entity (object/scene/style) appears consistently across all images
"""
    return prompt

# ========================== Case Generation Functions ==========================
def generate_one_case(task_config: TaskConfig, entity: Entity, client: OpenAI) -> Optional[Dict]:
    entity_json = json.dumps(entity.to_dict(), ensure_ascii=False)
    system_prompt = build_generation_system_prompt(task_config)
    for attempt in range(1, 4):
        try:
            resp = client.chat.completions.create(
                model=MODEL_TEXT,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Entity:\n{entity_json}\n\nGenerate ONE case."}
                ],
                temperature=0.0, max_tokens=4000
            )
            check = _check_api_error_and_handle(resp)
            if check == 'retry':
                continue
            txt = resp.choices[0].message.content.strip()
            txt = txt.replace("```json", "").replace("```", "").strip()
            data = json.loads(txt)
            if all(k in data for k in ["prompt", "question", "answer"]):
                return data
            else:
                print(f"[generate_one_case] Missing keys (attempt {attempt})")
        except Exception as e:
            print(f"[generate_one_case] Attempt {attempt} failed: {e}")
            if attempt == 3:
                raise
            time.sleep(RETRY_SLEEP)
    return None

def generate_multi_image_spec(task_config: TaskConfig, entity: Entity,
                              client: OpenAI) -> Optional[MultiImageSpec]:
    entity_json = json.dumps(entity.to_dict(), ensure_ascii=False)
    system_prompt = build_multi_image_system_prompt(task_config)
    for attempt in range(1, 4):
        try:
            resp = client.chat.completions.create(
                model=MODEL_TEXT,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Entity:\n{entity_json}\n\nGenerate ONE multi-image VQA case."}
                ],
                temperature=0.0, max_tokens=8000
            )
            check = _check_api_error_and_handle(resp)
            if check == 'retry':
                continue
            txt = resp.choices[0].message.content.strip()
            txt = txt.replace("```json", "").replace("```", "").strip()
            spec_dict = json.loads(txt)
            if not all(k in spec_dict for k in ["image_prompts", "question", "answer"]):
                print(f"[generate_multi_image_spec] Missing top-level keys (attempt {attempt})")
                continue
            image_prompts = []
            for ip_dict in spec_dict.get("image_prompts", []):
                try:
                    ip = ImagePromptSpec(
                        index=ip_dict.get("index"),
                        type=ip_dict.get("type"),
                        prompt=ip_dict.get("prompt"),
                        ref_image_index=ip_dict.get("ref_image_index")
                    )
                    image_prompts.append(ip)
                except Exception as e:
                    print(f"[generate_multi_image_spec] Failed to parse image_prompt: {e}")
                    continue
            if len(image_prompts) != task_config.num_images:
                print(f"[generate_multi_image_spec] Expected {task_config.num_images} images, "
                      f"got {len(image_prompts)}")
                continue
            return MultiImageSpec(
                image_prompts=image_prompts,
                question=spec_dict.get("question", ""),
                answer=spec_dict.get("answer", ""),
                metadata=spec_dict.get("metadata", {})
            )
        except Exception as e:
            print(f"[generate_multi_image_spec] Attempt {attempt} failed: {e}")
            if attempt == 3:
                raise
            time.sleep(RETRY_SLEEP)
    return None

# ========================== Multi-Image Execution ==========================
def execute_multi_image_spec(spec: MultiImageSpec,
                             t2i_req_q: multiprocessing.Queue,
                             t2i_resp_q: multiprocessing.Queue,
                             edit_req_q: multiprocessing.Queue,
                             edit_resp_q: multiprocessing.Queue,
                             aspect_ratio: str = "1:1",
                             max_retries: int = 3) -> Optional[List[Image.Image]]:
    """Execute multi-image generation/editing sequence."""
    width, height = get_aspect_dimensions(aspect_ratio)
    pil_images = []
    image_store = {}

    for ip in spec.image_prompts:
        try:
            if ip.type == "generate":
                img = generate_image(
                    ip.prompt, t2i_req_q, t2i_resp_q,
                    width=width, height=height, max_retries=max_retries
                )
                if img is None:
                    print(f"[execute] T2I failed for image {ip.index}")
                    return None
                pil_images.append(img)
                image_store[ip.index] = img
            elif ip.type == "edit":
                if ip.ref_image_index is None or ip.ref_image_index not in image_store:
                    print(f"[execute] ERROR: edit image {ip.index} references invalid "
                          f"ref_image_index {ip.ref_image_index}")
                    return None
                ref_img = image_store[ip.ref_image_index]
                edited = edit_image(
                    ref_img, ip.prompt, edit_req_q, edit_resp_q,
                    width=width, height=height,
                    max_retries=max_retries
                )
                if edited is None:
                    print(f"[execute] Edit failed for image {ip.index}")
                    return None
                pil_images.append(edited)
                image_store[ip.index] = edited
            else:
                print(f"[execute] ERROR: Unknown image_prompt type: {ip.type}")
                return None
        except Exception as e:
            print(f"[execute] ERROR at image {ip.index}: {e}")
            return None
    return pil_images

# ========================== Case Processing ==========================
def process_one_case_single_image(args_tuple):
    """Single image pipeline — uses vllm-omni for generation/editing."""
    (qid, entity, pool_sampler, task_config, max_iter, output_dir, use_edit,
     result_lists, global_lock,
     t2i_req_q, t2i_resp_q, edit_req_q, edit_resp_q,
     aspect_ratio, verifier_base_url, verifier_model) = args_tuple

    client_text = OpenAI(api_key=API_KEY_2, base_url=API_BASE_2)
    client_check = OpenAI(api_key="EMPTY", base_url=verifier_base_url)
    width, height = get_aspect_dimensions(aspect_ratio)
    current_entity = entity

    while True:
        if current_entity is None:
            with global_lock:
                current_entity = pool_sampler.sample(task_config)
            if current_entity is None:
                print(f"[qid {qid}] FAILED: Pool completely exhausted")
                return None

        triplet = None
        for attempt in range(1, 4):
            try:
                triplet = generate_one_case(task_config, current_entity, client_text)
                if triplet:
                    break
            except Exception as e:
                print(f"[qid {qid}] Generate case attempt {attempt} failed: {e}")
        if not triplet:
            current_entity = None
            continue

        statement = generate_statement_from_qa(triplet["question"], triplet["answer"], client_text)
        image_path = os.path.join(output_dir, f"q{qid:05d}.png")
        success = False

        for outer in range(1, max_iter + 1):
            try:
                pil_image = generate_image(
                    f"generate an image: {triplet['prompt']}",
                    t2i_req_q, t2i_resp_q,
                    width=width, height=height
                )
                if pil_image is None:
                    print(f"[qid {qid}] T2I returned None on attempt {outer}")
                    continue

                if check_image_consistency(
                        statement, pil_image, client_check, verifier_model):
                    os.makedirs(os.path.dirname(image_path), exist_ok=True)
                    pil_image.save(image_path)
                    success = True
                    break
                else:
                    print(f"[qid {qid}] Verification FAILED on attempt {outer} (generated)")
                    print(f"  Statement: {statement}")
                    if use_edit:
                        try:
                            edit_prompt = (f"Make the image exactly match: '{statement}'. "
                                           f"Only modify what's needed.")
                            edited = edit_image(
                                pil_image, edit_prompt, edit_req_q, edit_resp_q,
                                width=width, height=height
                            )
                            if edited is not None and check_image_consistency(
                                    statement, edited, client_check, verifier_model):
                                os.makedirs(os.path.dirname(image_path), exist_ok=True)
                                edited.save(image_path)
                                success = True
                                break
                            else:
                                print(f"[qid {qid}] Verification FAILED on attempt {outer} (edited)")
                        except Exception as e:
                            print(f"[qid {qid}] Edit ERROR on attempt {outer}: {e}")
            except Exception as e:
                print(f"[qid {qid}] Generation ERROR on attempt {outer}: {e}")

        if success:
            result_lists["triplets"][qid] = triplet
            result_lists["paths"][qid] = [image_path]
            result_lists["prompts"].append({
                "qid": qid, "prompt": triplet["prompt"],
                "question": triplet["question"], "answer": triplet["answer"],
                "metadata": triplet.get("metadata", {})
            })
            result_lists["statements"].append({
                "qid": qid, "statement": statement,
                "question": triplet["question"], "answer": triplet["answer"]
            })
            return {"qid": qid, "success": True}
        else:
            print(f"[qid {qid}] Failed after {max_iter} attempts, trying new entity...")
            current_entity = None

def process_one_case_multi_image(args_tuple):
    """Multi-image pipeline — uses vllm-omni for generation/editing."""
    (qid, entity, pool_sampler, task_config, max_iter, output_dir, use_edit,
     result_lists, global_lock,
     t2i_req_q, t2i_resp_q, edit_req_q, edit_resp_q,
     aspect_ratio, verifier_base_url, verifier_model) = args_tuple

    client_text = OpenAI(api_key=API_KEY_2, base_url=API_BASE_2)
    client_check = OpenAI(api_key="EMPTY", base_url=verifier_base_url)
    current_entity = entity

    while True:
        if current_entity is None:
            with global_lock:
                current_entity = pool_sampler.sample(task_config)
            if current_entity is None:
                print(f"[qid {qid}] FAILED: Pool completely exhausted (multi-image)")
                return None

        spec = None
        for attempt in range(1, 4):
            try:
                spec = generate_multi_image_spec(task_config, current_entity, client_text)
                if spec:
                    break
            except Exception as e:
                print(f"[qid {qid}] Generate multi-image spec attempt {attempt} failed: {e}")
        if not spec:
            print(f"[qid {qid}] Failed to generate spec, trying new entity...")
            current_entity = None
            continue

        statement = generate_statement_from_qa(spec.question, spec.answer, client_text)
        success = False

        for outer in range(1, max_iter + 1):
            try:
                pil_images = execute_multi_image_spec(
                    spec, t2i_req_q, t2i_resp_q, edit_req_q, edit_resp_q,
                    aspect_ratio=aspect_ratio
                )
                if pil_images is None:
                    print(f"[qid {qid}] Image generation/edit ERROR on attempt {outer}")
                    continue

                if verify_multi_image_consistency(
                        statement, pil_images, client_check, verifier_model):
                    image_paths = []
                    for img_idx, pil_img in enumerate(pil_images):
                        img_path = os.path.join(output_dir, f"q{qid:05d}_{img_idx}.png")
                        os.makedirs(os.path.dirname(img_path), exist_ok=True)
                        pil_img.save(img_path)
                        image_paths.append(img_path)
                    success = True
                    break
                else:
                    print(f"[qid {qid}] Verification FAILED on attempt {outer}")
                    print(f"  Statement: {statement}")
            except Exception as e:
                print(f"[qid {qid}] ERROR on attempt {outer}: {e}")

        if success:
            result_lists["multi_specs"][qid] = spec.to_dict()
            result_lists["paths"][qid] = image_paths
            result_lists["prompts"].append({
                "qid": qid,
                "image_prompts": [
                    {"index": ip.index, "type": ip.type, "prompt": ip.prompt,
                     "ref_image_index": ip.ref_image_index}
                    for ip in spec.image_prompts
                ],
                "question": spec.question, "answer": spec.answer,
                "metadata": spec.metadata
            })
            result_lists["statements"].append({
                "qid": qid, "statement": statement,
                "question": spec.question, "answer": spec.answer,
                "num_images": len(pil_images)
            })
            return {"qid": qid, "success": True}
        else:
            print(f"[qid {qid}] Verification failed after {max_iter} attempts, "
                  f"trying new entity...")
            current_entity = None

# ========================== Annotation Building ==========================
def build_annotations(ids: List[int], paths: Dict[int, List[str]],
                      triplets: Dict[int, Dict], output_path: str,
                      mode: str = "single"):
    result = []
    if mode == "single":
        for qid in ids:
            triplet = triplets.get(qid, {})
            img_path = paths.get(qid, [None])[0]
            messages = [
                {"role": "user", "content": f"<image>\n{triplet.get('question', '')}"},
                {"role": "assistant", "content": triplet.get("answer", "")}
            ]
            result.append({
                "messages": messages,
                "images": [img_path] if img_path else [],
                "qid": qid,
                "prompt": triplet.get("prompt", ""),
                "metadata": triplet.get("metadata", {})
            })
    elif mode == "multi":
        for qid in ids:
            multi_spec = triplets.get(qid, {})
            img_paths = paths.get(qid, [])
            messages = [
                {"role": "user", "content": f"<images>\n{multi_spec.get('question', '')}"},
                {"role": "assistant", "content": multi_spec.get("answer", "")}
            ]
            result.append({
                "messages": messages,
                "images": img_paths,
                "qid": qid,
                "image_prompts": [
                    {"index": ip.get("index"), "type": ip.get("type"),
                     "prompt": ip.get("prompt"), "ref_image_index": ip.get("ref_image_index")}
                    for ip in multi_spec.get("image_prompts", [])
                ],
                "metadata": multi_spec.get("metadata", {})
            })
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Annotation saved: {output_path} ({len(result)} cases, mode={mode})")

# ========================== Main ==========================
def main():
    parser = argparse.ArgumentParser(
        description="God Engine v8 resume - local vLLM Qwen2.5-VL verifier with checkpoints"
    )

    # Config
    parser.add_argument('--task', help='Task short description (if no config file)')
    parser.add_argument('--config', help='Path to JSON config file')
    parser.add_argument('--save_config_template', help='Save config template to this path')

    # Generation parameters
    parser.add_argument('--num', type=int, default=100, help='Number of cases to generate')
    parser.add_argument('--mode', choices=['single', 'multi'], default='single')
    parser.add_argument('--num_objects', type=int, default=1)
    parser.add_argument('--num_images', type=int, default=1)
    parser.add_argument('--multi_image_form',
                        choices=['multi_generate', 'story_chain', 'mixed'],
                        default='story_chain')

    # Pool config
    parser.add_argument('--objects_size', type=int, default=20)
    parser.add_argument('--attributes_size', type=int, default=20)
    parser.add_argument('--scenes_size', type=int, default=20)
    parser.add_argument('--styles_size', type=int, default=20)
    parser.add_argument('--max_items_per_call', type=int, default=MAX_ITEMS_PER_LLM_CALL)
    parser.add_argument('--llm_decide_attr_size', action='store_true', default=False)
    parser.add_argument('--objects', nargs='+')
    parser.add_argument('--attributes', nargs='+')
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--styles', nargs='+')
    parser.add_argument('--global_pool', help='Path to global pool JSON file')
    parser.add_argument('--generate_missing', action='store_true', default=True)

    # Runtime
    parser.add_argument('--max_iter', type=int, default=3)
    parser.add_argument('--output_dir', default='./output')
    parser.add_argument('--annotation_output', default='annotations.json')
    parser.add_argument('--prompts_output', default='prompts.jsonl')
    parser.add_argument('--statements_output', default='statements.jsonl')
    parser.add_argument('--pool_output', default='pool.json')
    parser.add_argument('--combination_pool_output', default='combination_pool.json')
    parser.add_argument('--resume_state_output', default='resume_state.json')
    parser.add_argument('--resume', dest='resume', action='store_true', default=True,
                        help='Resume from output_dir if pool/state files exist')
    parser.add_argument('--no_resume', dest='resume', action='store_false',
                        help='Ignore existing resume state and start a fresh run')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--parallel', type=int, default=4)
    parser.add_argument('--cache_root', default=DEFAULT_CACHE_ROOT,
                        help='Local cache root.')
    parser.add_argument('--use_edit', action='store_true', default=False,
                        help='Enable image editing repair after failed verification')

    # Local vLLM verifier config
    parser.add_argument('--verifier_model', default=DEFAULT_VERIFIER_MODEL,
                        help='Path to Qwen2.5-VL verifier model')
    parser.add_argument('--verifier_served_model_name',
                        default=DEFAULT_VERIFIER_SERVED_MODEL,
                        help='Model name exposed by the local vLLM server')
    parser.add_argument('--verifier_base_url', default=None,
                        help='Use an existing OpenAI-compatible local verifier endpoint')
    parser.add_argument('--no_start_verifier', action='store_true', default=False,
                        help='Do not start verifier server; wait for --verifier_host/port endpoint')
    parser.add_argument('--verifier_host', default='127.0.0.1',
                        help='Host for local verifier vLLM server')
    parser.add_argument('--verifier_port', type=int, default=8008,
                        help='Port for local verifier vLLM server. 0 picks a free port.')
    parser.add_argument('--verifier_gpus', default='2',
                        help='GPU IDs for local Qwen2.5-VL verifier server')
    parser.add_argument('--verifier_tensor_parallel_size', type=int, default=0,
                        help='Verifier TP size. 0 means number of --verifier_gpus.')
    parser.add_argument('--verifier_dtype', default='bfloat16',
                        choices=['auto', 'float16', 'bfloat16', 'float32'],
                        help='Verifier vLLM dtype')
    parser.add_argument('--verifier_gpu_memory_utilization', type=float, default=0.80,
                        help='vLLM GPU memory utilization for verifier')
    parser.add_argument('--verifier_max_model_len', type=int, default=4096,
                        help='Verifier max model length')
    parser.add_argument('--verifier_max_num_seqs', type=int, default=4,
                        help='Verifier vLLM max_num_seqs')
    parser.add_argument('--verifier_max_images', type=int, default=8,
                        help='Max images per verifier prompt')
    parser.add_argument('--verifier_startup_timeout', type=int, default=900,
                        help='Seconds to wait for verifier vLLM server startup')
    parser.add_argument('--verifier_log_path', default=None,
                        help='Log path for the verifier vLLM server')
    parser.add_argument('--verifier_trust_remote_code', action='store_true', default=False,
                        help='Pass --trust-remote-code to verifier vLLM server')

    # vllm-omni model config
    parser.add_argument('--t2i_model', default=DEFAULT_T2I_MODEL,
                        help='Path to text-to-image model')
    parser.add_argument('--edit_model', default=DEFAULT_EDIT_MODEL,
                        help='Path to image editing model')
    parser.add_argument('--t2i_gpus', default='0,1',
                        help='GPU IDs for T2I pipeline (e.g., "0,1")')
    parser.add_argument('--edit_gpus', default='2,3',
                        help='GPU IDs for edit pipeline (e.g., "2,3")')
    parser.add_argument('--num_inference_steps', type=int, default=50,
                        help='Diffusion inference steps')
    parser.add_argument('--cfg_scale', type=float, default=4.0,
                        help='Classifier-free guidance scale')
    parser.add_argument('--aspect_ratio', default='1:1',
                        choices=list(ASPECT_RATIOS.keys()),
                        help='Output image aspect ratio')
    parser.add_argument('--negative_prompt', default=DEFAULT_NEGATIVE_PROMPT,
                        help='Negative prompt for image generation')
    parser.add_argument('--cache_backend', default=None, choices=['cache_dit', 'tea_cache'],
                        help='Cache acceleration backend (cache_dit recommended)')
    parser.add_argument('--t2i_tensor_parallel_size', type=int, default=0,
                        help='T2I TP size. 0 means number of --t2i_gpus.')
    parser.add_argument('--edit_tensor_parallel_size', type=int, default=0,
                        help='Edit TP size. 0 means number of --edit_gpus.')
    parser.add_argument('--ulysses_degree', type=int, default=1,
                        help='Sequence-parallel Ulysses degree.')
    parser.add_argument('--ring_degree', type=int, default=1,
                        help='Sequence-parallel ring degree.')
    parser.add_argument('--cfg_parallel_size', type=int, default=1, choices=[1, 2, 3],
                        help='Classifier-free guidance parallel size.')
    parser.add_argument('--vae_patch_parallel_size', type=int, default=1,
                        help='VAE patch parallel size.')
    parser.add_argument('--enable_cpu_offload', action='store_true', default=False,
                        help='Enable vLLM-Omni model-level CPU offload.')
    parser.add_argument('--enable_layerwise_offload', action='store_true', default=False,
                        help='Enable vLLM-Omni layerwise DiT offload.')
    parser.add_argument('--vae_use_slicing', action='store_true', default=False,
                        help='Enable VAE slicing.')
    parser.add_argument('--vae_use_tiling', action='store_true', default=False,
                        help='Enable VAE tiling.')
    parser.add_argument('--no_enforce_eager', action='store_true', default=False,
                        help='Allow torch compile/cudagraph paths instead of enforce_eager.')
    parser.add_argument('--attention_backend', default='TORCH_SDPA', choices=ATTENTION_BACKENDS,
                        help='Diffusion attention backend override. L40 fallback should use TORCH_SDPA.')
    parser.add_argument('--cuda_alloc_conf', default=None,
                        help='PYTORCH_CUDA_ALLOC_CONF for child workers. Default unsets it.')
    parser.add_argument('--init_timeout', type=int, default=3600,
                        help='vLLM-Omni init timeout in seconds.')
    parser.add_argument('--warmup_timeout', type=int, default=1200,
                        help='Pipeline warmup response timeout in seconds.')
    parser.add_argument('--warmup_size', type=int, default=256,
                        help='Square warmup image size.')

    args = parser.parse_args()

    if args.save_config_template:
        save_config_template(args.save_config_template)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_root, exist_ok=True)

    # ========== Load or build task config ==========
    if args.config:
        print(f"Loading config from: {args.config}")
        task_config = load_config_from_json(args.config)
    else:
        print("Building config from command-line arguments")
        pool_cfg = PoolConfig(
            objects=args.objects, attributes=args.attributes,
            scenes=args.scenes, styles=args.styles,
            generate_missing=args.generate_missing,
            use_global_pool=args.global_pool
        )
        task_config = TaskConfig(
            task_id=args.task or "default",
            description=args.task or "VQA task",
            mode=args.mode, num_objects=args.num_objects,
            num_images=args.num_images,
            multi_image_form=args.multi_image_form,
            pool_config=pool_cfg
        )

    print(f"\n{'='*60}")
    print(f"Task: {task_config.task_id}")
    print(f"Description: {task_config.description}")
    print(f"Mode: {task_config.mode} | Objects: {task_config.num_objects} | "
          f"Images: {task_config.num_images}")
    print(f"T2I Model: {args.t2i_model} on GPUs {args.t2i_gpus}")
    print(f"Edit Model: {args.edit_model} on GPUs {args.edit_gpus}")
    print(f"Verifier Model: {args.verifier_model} on GPUs {args.verifier_gpus}")
    print(f"Steps: {args.num_inference_steps} | CFG: {args.cfg_scale} | "
          f"Aspect: {args.aspect_ratio}")
    print(f"Cache: {args.cache_backend or 'none'}")
    print(f"Attention backend: {args.attention_backend}")
    print(f"Parallel: T2I TP={args.t2i_tensor_parallel_size or _gpu_count(args.t2i_gpus)}, "
          f"Edit TP={args.edit_tensor_parallel_size or _gpu_count(args.edit_gpus)}, "
          f"Ulysses={args.ulysses_degree}, Ring={args.ring_degree}, "
          f"CFG={args.cfg_parallel_size}, VAE-PP={args.vae_patch_parallel_size}")
    print(f"Offload: CPU={args.enable_cpu_offload}, layerwise={args.enable_layerwise_offload}, "
          f"VAE slicing={args.vae_use_slicing}, VAE tiling={args.vae_use_tiling}")
    print(f"PYTORCH_CUDA_ALLOC_CONF: {args.cuda_alloc_conf or '<unset in workers>'}")
    if task_config.mode == "multi":
        print(f"Multi-image form: {task_config.multi_image_form}")
    print(f"{'='*60}\n")

    pool_path = os.path.join(args.output_dir, args.pool_output)
    combination_pool_path = os.path.join(args.output_dir, args.combination_pool_output)
    state_path = os.path.join(args.output_dir, args.resume_state_output)

    # ========== Load or Build Pool ==========
    if args.resume and os.path.exists(pool_path):
        pool_cfg = load_pool_config_from_file(pool_path)
        task_config.pool_config = pool_cfg
        print(f"Resume: loaded pool from {pool_path}")
    else:
        client_main = OpenAI(api_key=API_KEY_2, base_url=API_BASE_2)
        pool_cfg = build_adaptive_pool(
            task_config, client_main,
            objects_size=args.objects_size,
            attributes_size=args.attributes_size,
            scenes_size=args.scenes_size,
            styles_size=args.styles_size,
            max_items_per_call=args.max_items_per_call,
            llm_decide_attr_size=args.llm_decide_attr_size
        )
        task_config.pool_config = pool_cfg

        pool_data = {
            "objects": pool_cfg.objects or [],
            "attributes": pool_cfg.attributes or [],
            "scenes": pool_cfg.scenes or [],
            "styles": pool_cfg.styles or [],
            "custom_attributes": pool_cfg.custom_attributes
        }
        write_json_atomic(pool_data, pool_path)
        print(f"Pool saved to: {pool_path}\n")

    # ========== Load or Build Combination Pool ==========
    if args.resume and os.path.exists(combination_pool_path):
        with open(combination_pool_path, 'r', encoding='utf-8') as f:
            combination_pool = json.load(f)
        print(f"Resume: loaded combination pool from {combination_pool_path}")
    else:
        combination_pool = build_combination_pool(pool_cfg, task_config)
        write_json_atomic(combination_pool, combination_pool_path)
        print(f"Combination pool saved to: {combination_pool_path}")
    if not combination_pool:
        print("ERROR: No combinations generated!")
        return

    # ========== Load Resume State ==========
    global_lock = threading.Lock()
    resume_state = load_resume_state(state_path) if args.resume else {}
    result_dicts = result_dicts_from_state(resume_state)

    completed_ids = set(int(qid) for qid in resume_state.get("completed_ids", []))
    triplets_to_use = (result_dicts["multi_specs"] if task_config.mode == "multi"
                       else result_dicts["triplets"])
    completed_ids.update(int(qid) for qid in triplets_to_use.keys())

    print(f"  Pool size: {len(combination_pool):,}")
    pool_sampler = PoolSampler(combination_pool, pool_cfg)
    if args.resume and resume_state:
        saved_pos = int(resume_state.get("sampler_pos", 0))
        pool_sampler.current_pos = max(0, min(saved_pos, len(combination_pool)))
        print(f"Resume: loaded {len(completed_ids)} completed cases")
        print(f"Resume: sampler position {pool_sampler.current_pos}/{len(combination_pool)}")

    # ========== Prepare Pending Tasks ==========
    pending_qids = [qid for qid in range(1, args.num + 1) if qid not in completed_ids]
    tasks = []
    for qid in pending_qids:
        tasks.append((qid, None, pool_sampler, task_config, args.max_iter,
                       args.output_dir, args.use_edit, result_dicts, global_lock))
    print(f"Prepared {len(tasks)} pending tasks ({len(completed_ids)}/{args.num} already complete)\n")

    if not tasks:
        print("Nothing to do; target count is already complete.")
        save_resume_checkpoint(args, task_config, pool_sampler, result_dicts, state_path)
        return

    process_func = (process_one_case_multi_image if task_config.mode == "multi"
                    else process_one_case_single_image)

    verifier_process, verifier_base_url = start_local_vllm_verifier(args)

    # ========== Start vllm-omni pipeline processes ==========
    ctx = multiprocessing.get_context("spawn")
    t2i_gpu_groups = _split_gpu_groups(args.t2i_gpus)
    t2i_req_queues = [ctx.Queue() for _ in t2i_gpu_groups]
    t2i_resp_q = ctx.Queue()
    edit_req_q = ctx.Queue()
    edit_resp_q = ctx.Queue()

    t2i_processes = []
    for idx, gpu_group in enumerate(t2i_gpu_groups):
        t2i_processes.append(ctx.Process(
            target=_t2i_pipeline_worker,
            args=(args.t2i_model, gpu_group, t2i_req_queues[idx], t2i_resp_q,
                  args.num_inference_steps, args.cfg_scale, args.negative_prompt,
                  args.cache_backend, args.t2i_tensor_parallel_size,
                  args.ulysses_degree, args.ring_degree, args.cfg_parallel_size,
                  args.vae_patch_parallel_size,
                  args.enable_cpu_offload, args.enable_layerwise_offload,
                  args.vae_use_slicing, args.vae_use_tiling,
                  not args.no_enforce_eager, args.attention_backend,
                  args.cuda_alloc_conf, args.init_timeout)
        ))
    needs_edit_pipeline = args.use_edit or task_config.mode == "multi"
    edit_process = None
    if needs_edit_pipeline:
        edit_process = ctx.Process(
            target=_edit_pipeline_worker,
            args=(args.edit_model, args.edit_gpus, edit_req_q, edit_resp_q,
                  args.num_inference_steps, args.cfg_scale, args.negative_prompt,
                  args.cache_backend, args.edit_tensor_parallel_size,
                  args.ulysses_degree, args.ring_degree, args.cfg_parallel_size,
                  args.vae_patch_parallel_size,
                  args.enable_cpu_offload, args.enable_layerwise_offload,
                  args.vae_use_slicing, args.vae_use_tiling,
                  not args.no_enforce_eager, args.attention_backend,
                  args.cuda_alloc_conf, args.init_timeout)
        )

    print("Starting vllm-omni pipeline processes...")
    for proc in t2i_processes:
        proc.start()
    if edit_process is not None:
        edit_process.start()

    # Wait for pipelines to be ready (warm-up ping)
    print(f"Waiting for {len(t2i_processes)} T2I pipeline worker(s) to initialize...")
    _warmup_start = time.time()
    warmup_ids = []
    for idx, req_q in enumerate(t2i_req_queues):
        request_id = f"warmup-t2i-{idx}-{uuid.uuid4().hex}"
        warmup_ids.append(request_id)
        req_q.put({"request_id": request_id, "prompt": "warmup",
                   "width": args.warmup_size, "height": args.warmup_size,
                   "num_inference_steps": 1})
    pending_warmups = set(warmup_ids)
    while pending_warmups:
        warmup_resp = t2i_resp_q.get(timeout=args.warmup_timeout)
        if "error" in warmup_resp:
            raise RuntimeError(f"T2I warmup failed: {warmup_resp['error']}")
        request_id = warmup_resp.get("request_id")
        pending_warmups.discard(request_id)
    print(f"T2I pipeline workers ready ({time.time() - _warmup_start:.1f}s)")

    if edit_process is not None:
        print("Waiting for Edit pipeline to initialize...")
        _warmup_start = time.time()
        warmup_img = Image.new("RGB", (args.warmup_size, args.warmup_size), color="red")
        edit_req_q.put({"prompt": "warmup", "image": warmup_img,
                        "num_inference_steps": 1})
        warmup_resp = edit_resp_q.get(timeout=args.warmup_timeout)
        if "error" in warmup_resp:
            raise RuntimeError(f"Edit warmup failed: {warmup_resp['error']}")
        print(f"Edit pipeline ready ({time.time() - _warmup_start:.1f}s)")

    # ========== Run case processing ==========
    t2i_dispatcher = RoundRobinRequestDispatcher(t2i_req_queues, "t2i")
    t2i_response_router = PipelineResponseRouter(t2i_resp_q, "t2i")
    edit_response_router = (PipelineResponseRouter(edit_resp_q, "edit")
                            if edit_process is not None else None)

    # Extend task args with pipeline queues and aspect_ratio
    extended_tasks = [
        task + (t2i_dispatcher, t2i_response_router, edit_req_q, edit_response_router,
                args.aspect_ratio, verifier_base_url, args.verifier_served_model_name)
        for task in tasks
    ]

    print(f"\nGenerating {len(tasks)} pending cases with {args.parallel} parallel workers "
          f"(mode={task_config.mode})...\n")
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = [executor.submit(process_func, task) for task in extended_tasks]
        with tqdm(total=args.num, initial=len(completed_ids), desc="Completed cases") as pbar:
            for future in as_completed(futures):
                try:
                    res = future.result()
                    if res:
                        with global_lock:
                            save_resume_checkpoint(
                                args, task_config, pool_sampler, result_dicts, state_path
                            )
                        pbar.update(1)
                except Exception as e:
                    print(f"Worker error: {e}")

    # ========== Shutdown pipeline processes ==========
    print("\nShutting down pipeline processes...")
    t2i_dispatcher.put(None)
    if edit_process is not None:
        edit_req_q.put(None)
    for proc in t2i_processes:
        proc.join(timeout=30)
    if edit_process is not None:
        edit_process.join(timeout=30)
    for proc in t2i_processes:
        if proc.is_alive():
            proc.terminate()
    if edit_process is not None and edit_process.is_alive():
        edit_process.terminate()
    t2i_response_router.close()
    if edit_response_router is not None:
        edit_response_router.close()
    stop_local_vllm_verifier(verifier_process)

    # ========== Save final results ==========
    triplets_to_use = (result_dicts["multi_specs"] if task_config.mode == "multi"
                       else result_dicts["triplets"])
    save_resume_checkpoint(args, task_config, pool_sampler, result_dicts, state_path)

    print(f"\n{'='*60}")
    print(f"Generation complete!")
    print(f"Output directory: {args.output_dir}")
    print(f"Total cases: {len(triplets_to_use)}")
    print(f"Mode: {task_config.mode}")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()
