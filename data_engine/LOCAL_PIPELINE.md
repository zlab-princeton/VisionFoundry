# Local image generation and verification

`local_pipeline.py` is the resumable local variant. It uses Qwen-Image-2512 through vLLM-Omni and runs Qwen2.5-VL-3B-Instruct as a local vLLM verifier. The prompt and embedding calls still require an OpenAI-compatible text endpoint. Qwen-Image-Edit-2511 is needed only for editing or modes that use the editing worker.

Install the text client dependencies in `data_engine/requirements.txt` and install compatible vLLM and vLLM-Omni builds. The recorded generation environment used Python 3.10, PyTorch 2.10.0, vLLM 0.18.0, vLLM-Omni 0.18.0 and SDPA; consult the private environment inventory for exact packages and any local patches. Use model IDs or local snapshots via the command-line model options. The example assumes a compatible CUDA setup and enough memory for two image GPUs and one verifier GPU.

```bash
export OPENAI_API_KEY=...                  # Set at runtime, not in Git
# export OPENAI_BASE_URL=https://your-compatible-endpoint.example/v1
# export MMVP_MODEL_TEXT=your-text-model

python data_engine/local_pipeline.py \
  --task 'Orientation and Direction' --num 10 --mode single \
  --t2i_gpus '0,1' --verifier_gpus '2' \
  --num_inference_steps 20 --cfg_scale 4 \
  --parallel 4 --max_iter 1 --output_dir ./local_orientation
```

Set `VISIONFOUNDRY_API_KEY_2` / `VISIONFOUNDRY_API_BASE_2` for text generation and `VISIONFOUNDRY_API_KEY_4` / `VISIONFOUNDRY_API_BASE_4` for embeddings if you use separate endpoints. Repeat the command with the same data and output settings to resume. Avoid simultaneous writers in one output directory. Device numbers are relative to the GPUs visible to the process.

Portable dataset paths can be materialized before training:

```bash
python data_engine/materialize_paths.py annotations.json /tmp/annotations-absolute.json \
  --data-root /path/to/private_dataset
```
