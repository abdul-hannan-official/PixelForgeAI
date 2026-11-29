"""Environment self-check: python, torch, CUDA, GPU, libraries, data dir.

Usage:  .venv\\Scripts\\python scripts\\check_env.py
"""
import importlib
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pixelforge.config import PATHS, SETTINGS  # noqa: E402

ok = True


def line(name, value, good=True):
    global ok
    ok &= good
    print(f"[{'OK ' if good else 'ERR'}] {name:<22} {value}")


line("Python", f"{platform.python_version()} ({sys.executable})", sys.version_info[:2] >= (3, 10))
try:
    import torch
    line("PyTorch", torch.__version__)
    line("CUDA runtime", torch.version.cuda, torch.version.cuda is not None)
    cuda = torch.cuda.is_available()
    line("CUDA available", cuda, cuda)
    if cuda:
        free, total = torch.cuda.mem_get_info(0)
        cap = torch.cuda.get_device_capability(0)
        arch = f"sm_{cap[0]}{cap[1]}"
        line("GPU", torch.cuda.get_device_name(0))
        line("VRAM", f"{free/1024**3:.2f} GB free / {total/1024**3:.2f} GB")
        line("Compute capability", arch, arch in torch.cuda.get_arch_list())
        x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        line("fp16 matmul test", f"ok, mean={float((x @ x).float().abs().mean()):.2f}")
except Exception as e:  # noqa: BLE001
    line("PyTorch", f"import failed: {e}", False)

for mod in ["diffusers", "transformers", "accelerate", "peft", "safetensors",
            "huggingface_hub", "gradio", "PIL", "numpy"]:
    try:
        m = importlib.import_module(mod)
        line(mod, getattr(m, "__version__", "?"))
    except Exception as e:  # noqa: BLE001
        line(mod, f"MISSING ({e.__class__.__name__}: {e})", False)

try:
    import bitsandbytes as bnb  # optional
    line("bitsandbytes (opt.)", bnb.__version__)
except Exception as e:  # noqa: BLE001
    print(f"[ -- ] {'bitsandbytes (opt.)':<22} not available ({e.__class__.__name__})")

free_gb = shutil.disk_usage(PATHS.root).free / 1024**3
line("Data directory", f"{PATHS.root} ({free_gb:.1f} GB free)", free_gb > 5)
line("Memory profile", SETTINGS.memory_profile)
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
