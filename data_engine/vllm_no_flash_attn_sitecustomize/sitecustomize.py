"""Hide broken external flash_attn from verifier vLLM subprocesses.

The shared conda env has a flash_attn wheel built against a different torch ABI.
vLLM can run without that package, but some paths check importlib.find_spec()
and import it opportunistically. This shim is injected only into the verifier
server subprocess via PYTHONPATH.
"""

import importlib.util

_orig_find_spec = importlib.util.find_spec


def _find_spec_without_flash_attn(name, package=None):
    if name == "flash_attn" or name.startswith("flash_attn."):
        return None
    return _orig_find_spec(name, package)


importlib.util.find_spec = _find_spec_without_flash_attn
