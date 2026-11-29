"""Curated catalog of models that are realistic on a 4 GB GPU.

Every entry lists the exact files to fetch (fp16 safetensors only) so that a
download never pulls multi-GB duplicates (fp32, .ckpt, safety checker...).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Files shared by every SD 1.5-style diffusers repo with an fp16 variant.
_SD15_FP16 = [
    "model_index.json",
    "scheduler/*.json",
    "tokenizer/*",
    "feature_extractor/*.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]

_SD15_FULL = [  # repos without fp16 variant files: fetch the default safetensors
    "model_index.json",
    "scheduler/*.json",
    "tokenizer/*",
    "feature_extractor/*.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]


@dataclass(frozen=True)
class CatalogEntry:
    key: str
    name: str
    repo_id: str
    kind: str  # "pipeline" | "lora" | "vae"
    size_gb: float
    allow_patterns: list[str] = field(default_factory=list)
    variant: str | None = None  # "fp16" when the repo ships *.fp16.safetensors
    pipeline: str = "sd15"  # sd15 | sd15_inpaint | sd21
    license: str = ""
    description: str = ""
    recommended: bool = False
    default_steps: int = 25
    default_guidance: float = 7.0
    native_size: int = 512


CATALOG: dict[str, CatalogEntry] = {e.key: e for e in [
    CatalogEntry(
        key="sd15", name="Stable Diffusion 1.5 (fp16)",
        repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5", kind="pipeline",
        size_gb=2.1, allow_patterns=_SD15_FP16, variant="fp16",
        license="CreativeML OpenRAIL-M", recommended=True,
        description="Primary model. Best quality/compatibility that fits 4 GB. "
                    "Text-to-image, image-to-image, LoRA base."),
    CatalogEntry(
        key="lcm_lora_sd15", name="LCM-LoRA for SD 1.5 (Fast mode)",
        repo_id="latent-consistency/lcm-lora-sdv1-5", kind="lora", size_gb=0.13,
        allow_patterns=["pytorch_lora_weights.safetensors"],
        license="OpenRAIL++", recommended=True,
        description="Enables 4-8 step generation (3-5x faster) with any SD 1.5 model."),
    CatalogEntry(
        key="taesd", name="TAESD tiny VAE decoder",
        repo_id="madebyollin/taesd", kind="vae", size_gb=0.01,
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
        license="MIT", recommended=True,
        description="Very fast, low-memory image decoder (slightly lower detail)."),
    CatalogEntry(
        key="sd15_inpaint", name="Stable Diffusion 1.5 Inpainting (fp16)",
        repo_id="stable-diffusion-v1-5/stable-diffusion-inpainting", kind="pipeline",
        size_gb=2.1, allow_patterns=_SD15_FP16, variant="fp16", pipeline="sd15_inpaint",
        license="CreativeML OpenRAIL-M",
        description="Dedicated inpainting model (better edits than the base model)."),
    CatalogEntry(
        key="bk_sdm_small", name="BK-SDM Small (distilled SD 1.5)",
        repo_id="nota-ai/bk-sdm-small", kind="pipeline", size_gb=2.0,
        allow_patterns=_SD15_FULL, license="CreativeML OpenRAIL-M",
        description="Architecturally compressed SD 1.5: faster, lower quality."),
    CatalogEntry(
        key="sd_turbo", name="SD-Turbo (1-4 steps)",
        repo_id="stabilityai/sd-turbo", kind="pipeline", size_gb=2.6,
        allow_patterns=_SD15_FP16, variant="fp16", pipeline="sd21",
        license="Stability AI Non-Commercial", default_steps=2, default_guidance=0.0,
        description="Distilled SD 2.1, very fast. Non-commercial licence."),
]}


def get(key: str) -> CatalogEntry:
    return CATALOG[key]


def by_kind(kind: str) -> list[CatalogEntry]:
    return [e for e in CATALOG.values() if e.kind == kind]
