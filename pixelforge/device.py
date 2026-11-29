"""Hardware detection and memory-profile selection."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DeviceInfo:
    cuda: bool
    name: str
    vram_total_gb: float
    vram_free_gb: float
    capability: tuple[int, int] | None
    torch_version: str
    cuda_runtime: str | None

    @property
    def summary(self) -> str:
        if not self.cuda:
            return f"CPU only (torch {self.torch_version})"
        return (f"{self.name} | {self.vram_free_gb:.1f}/{self.vram_total_gb:.1f} GB free | "
                f"sm_{self.capability[0]}{self.capability[1]} | torch {self.torch_version} "
                f"CUDA {self.cuda_runtime}")


def get_device_info() -> DeviceInfo:
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        return DeviceInfo(
            cuda=True,
            name=torch.cuda.get_device_name(0),
            vram_total_gb=total / 1024**3,
            vram_free_gb=free / 1024**3,
            capability=torch.cuda.get_device_capability(0),
            torch_version=torch.__version__,
            cuda_runtime=torch.version.cuda,
        )
    return DeviceInfo(False, "CPU", 0.0, 0.0, None, torch.__version__, None)


PROFILES = ("balanced", "low_vram", "minimal", "cpu")

PROFILE_HELP = {
    "balanced": "Whole model on GPU (fastest). Needs ~3.5 GB free VRAM.",
    "low_vram": "Model parts moved to GPU only when needed. Recommended for 4 GB cards.",
    "minimal": "Layer-by-layer offload. ~1 GB VRAM, very slow. Emergency fallback.",
    "cpu": "No GPU. Very slow (minutes per image).",
}


def auto_profile(info: DeviceInfo | None = None) -> str:
    info = info or get_device_info()
    if not info.cuda:
        return "cpu"
    if info.vram_total_gb >= 6:
        return "balanced"
    if info.vram_total_gb >= 3:
        return "low_vram"
    return "minimal"


def resolve_profile(requested: str) -> str:
    if requested == "auto" or requested not in PROFILES:
        return auto_profile()
    if requested != "cpu" and not torch.cuda.is_available():
        return "cpu"
    return requested


def next_lower_profile(profile: str) -> str | None:
    order = ["balanced", "low_vram", "minimal"]
    if profile in order and order.index(profile) < len(order) - 1:
        return order[order.index(profile) + 1]
    return None


def free_memory() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
