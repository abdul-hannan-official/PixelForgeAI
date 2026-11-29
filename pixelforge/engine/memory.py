"""Memory strategies that make Stable Diffusion fit on small GPUs."""
from __future__ import annotations

import torch

from ..device import free_memory


def apply_profile(pipe, profile: str) -> None:
    """(Re)apply a memory profile to a diffusers pipeline.

    Removes any previous offload hooks first, so profiles can be switched
    without reloading weights from disk.
    """
    try:
        pipe.remove_all_hooks()
    except Exception:
        pass
    pipe.to("cpu")
    free_memory()

    # Memory-efficient attention: PyTorch SDPA is the default attention
    # processor in diffusers; slicing further cuts the attention peak.
    if profile in ("low_vram", "minimal", "balanced"):
        pipe.enable_attention_slicing("auto" if profile == "balanced" else 1)
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        # Decode images one at a time / in tiles: avoids the VAE VRAM spike.
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
        if hasattr(vae, "enable_tiling") and profile in ("low_vram", "minimal"):
            vae.enable_tiling()

    if profile == "balanced":
        pipe.to("cuda")
    elif profile == "low_vram":
        pipe.enable_model_cpu_offload()
    elif profile == "minimal":
        pipe.enable_sequential_cpu_offload()
    # "cpu": stay on CPU


def execution_device(profile: str) -> str:
    return "cpu" if profile == "cpu" or not torch.cuda.is_available() else "cuda"
