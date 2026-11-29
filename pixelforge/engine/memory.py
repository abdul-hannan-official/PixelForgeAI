"""Memory strategies that make Stable Diffusion fit on small GPUs (4 GB VRAM)."""
from __future__ import annotations

import torch

from ..device import free_memory


def detach_hooks(pipe) -> None:
    """Remove both accelerate offload hooks and PixelForge helper hooks."""
    for h in getattr(pipe, "_pf_extra_hooks", ()):
        try:
            h.remove()
        except Exception:
            pass
    if hasattr(pipe, "_pf_extra_hooks"):
        pipe._pf_extra_hooks = []
    try:
        pipe.remove_all_hooks()
    except Exception:
        pass


def move_to_cpu(pipe) -> None:
    """Move all pipeline modules to CPU without triggering diffusers fp16 warnings."""
    try:
        pipe.to("cpu", silence_dtype_warnings=True)
    except TypeError:
        for comp in getattr(pipe, "components", {}).values():
            if isinstance(comp, torch.nn.Module):
                comp.to("cpu")


def _install_strict_vae_offload(pipe) -> None:
    """Ensure VAE is offloaded to CPU before UNet runs (critical for img2img/inpaint).

    In diffusers, StableDiffusionImg2ImgPipeline and StableDiffusionInpaintPipeline
    share ``model_cpu_offload_seq = "text_encoder->image_encoder->unet->vae"``.
    Because VAE encodes the init image *before* UNet denoises, accelerate's
    one-way chain leaves VAE resident on GPU alongside UNet, causing OOM on 4 GB cards.
    """
    unet = getattr(pipe, "unet", None)
    vae = getattr(pipe, "vae", None)
    if not isinstance(unet, torch.nn.Module) or not isinstance(vae, torch.nn.Module):
        return

    vae_user_hook = next(
        (h for h in getattr(pipe, "_all_hooks", ()) if getattr(h, "model", None) is vae),
        None,
    )

    def _offload_vae_before_unet(_mod, _inp):
        try:
            first_param = next(vae.parameters(), None)
            if first_param is not None and first_param.device.type == "cuda":
                if vae_user_hook is not None:
                    vae_user_hook.offload()
                else:
                    vae.to("cpu")
                torch.cuda.empty_cache()
        except Exception:
            pass

    handle = unet.register_forward_pre_hook(_offload_vae_before_unet, prepend=True)
    pipe._pf_extra_hooks = list(getattr(pipe, "_pf_extra_hooks", [])) + [handle]


def apply_profile(pipe, profile: str) -> None:
    """(Re)apply a memory profile to a diffusers pipeline.

    Removes any previous offload hooks first, so profiles can be switched
    without reloading weights from disk.
    """
    detach_hooks(pipe)
    move_to_cpu(pipe)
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
        _install_strict_vae_offload(pipe)
    elif profile == "minimal":
        pipe.enable_sequential_cpu_offload()
    # "cpu": stay on CPU


def execution_device(profile: str) -> str:
    return "cpu" if profile == "cpu" or not torch.cuda.is_available() else "cuda"
