"""Curated catalog of models that are realistic on a 4 GB GPU.

Every entry lists the exact files to fetch (fp16 safetensors only where
available) so that a download never pulls multi-GB duplicates (fp32, .ckpt,
safety checker, etc.). Sizes and file patterns were verified against the
Hugging Face Hub metadata API on 2026-11-29.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Files shared by SD 1.5-style diffusers repos that ship fp16 safetensors.
_SD15_FP16 = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "feature_extractor/preprocessor_config.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]

# SD 1.5 repos that only ship default (fp32) safetensors.
_SD15_FULL = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "feature_extractor/preprocessor_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]

# SD 2.1 / SD-Turbo repos (no feature_extractor folder).
_SD21_FP16 = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]


@dataclass(frozen=True)
class CatalogEntry:
    key: str
    name: str
    repo_id: str
    kind: str  # "pipeline" | "lora" | "vae"
    size_gb: float  # decimal GB (1e9 bytes)
    size_bytes: int = 0  # exact verified byte count from HF Hub
    allow_patterns: list[str] = field(default_factory=list)
    variant: str | None = None  # "fp16" when the repo ships *.fp16.safetensors
    pipeline: str = "sd15"  # sd15 | sd15_inpaint | sd21
    license: str = ""
    license_notes: str = ""
    description: str = ""
    recommended: bool = False
    default_steps: int = 25
    default_guidance: float = 7.0
    native_size: int = 512

    @property
    def size_gib(self) -> float:
        return (self.size_bytes / 1024**3) if self.size_bytes else self.size_gb * 0.9313


CATALOG: dict[str, CatalogEntry] = {e.key: e for e in [
    CatalogEntry(
        key="sd15",
        name="Stable Diffusion 1.5 (fp16)",
        repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        kind="pipeline",
        size_gb=2.13,
        size_bytes=2_134_194_467,
        allow_patterns=_SD15_FP16,
        variant="fp16",
        license="CreativeML OpenRAIL-M",
        license_notes=(
            "Permissive open license allowing personal and commercial use. "
            "Subject to Attachment A use-based restrictions (no illegal, harmful, "
            "defamatory, or non-consensual impersonation content); derivatives must "
            "carry the same use restrictions."
        ),
        recommended=True,
        description="Primary model. Best quality/compatibility that fits 4 GB VRAM. "
                    "Supports text-to-image, image-to-image, and LoRA adapters.",
    ),
    CatalogEntry(
        key="lcm_lora_sd15",
        name="LCM-LoRA for SD 1.5 (Fast mode)",
        repo_id="latent-consistency/lcm-lora-sdv1-5",
        kind="lora",
        size_gb=0.13,
        size_bytes=134_621_556,
        allow_patterns=["pytorch_lora_weights.safetensors"],
        license="OpenRAIL++",
        license_notes=(
            "OpenRAIL++ license permitting personal and commercial use subject to "
            "standard OpenRAIL use-based restrictions."
        ),
        recommended=True,
        description="Enables 4-8 step generation (3-5x faster) with any SD 1.5 model.",
    ),
    CatalogEntry(
        key="taesd",
        name="TAESD tiny VAE decoder",
        repo_id="madebyollin/taesd",
        kind="vae",
        size_gb=0.01,
        size_bytes=9_793_889,
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
        license="MIT",
        license_notes="MIT License (permissive; personal and commercial use with attribution).",
        recommended=True,
        description="Very fast, low-memory image decoder (slightly lower fine detail).",
    ),
    CatalogEntry(
        key="sd15_inpaint",
        name="Stable Diffusion 1.5 Inpainting (fp16)",
        repo_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        kind="pipeline",
        size_gb=2.13,
        size_bytes=2_134_223_289,
        allow_patterns=_SD15_FP16,
        variant="fp16",
        pipeline="sd15_inpaint",
        license="CreativeML OpenRAIL-M",
        license_notes="CreativeML OpenRAIL-M (same terms and use-based restrictions as SD 1.5).",
        description="Dedicated inpainting model (cleaner masked edits than base SD 1.5).",
    ),
    CatalogEntry(
        key="bk_sdm_small",
        name="BK-SDM Small (distilled SD 1.5)",
        repo_id="nota-ai/bk-sdm-small",
        kind="pipeline",
        size_gb=2.76,
        size_bytes=2_757_934_682,
        allow_patterns=_SD15_FULL,
        license="CreativeML OpenRAIL-M",
        license_notes="CreativeML OpenRAIL-M (ships fp32 weights on Hub; loaded in fp16 at runtime).",
        description="Architecturally compressed SD 1.5: faster inference, lower quality.",
    ),
    CatalogEntry(
        key="sd_turbo",
        name="SD-Turbo (1-4 steps)",
        repo_id="stabilityai/sd-turbo",
        kind="pipeline",
        size_gb=2.58,
        size_bytes=2_581_650_789,
        allow_patterns=_SD21_FP16,
        variant="fp16",
        pipeline="sd21",
        license="Stability AI Non-Commercial Research Community License",
        license_notes="Non-commercial research and personal evaluation only; commercial use requires a Stability AI membership.",
        default_steps=2,
        default_guidance=0.0,
        description="Distilled SD 2.1, very fast (1-4 steps). Non-commercial licence.",
    ),
]}


def get(key: str) -> CatalogEntry:
    return CATALOG[key]


def by_kind(kind: str) -> list[CatalogEntry]:
    return [e for e in CATALOG.values() if e.kind == kind]
