"""Image generation engine: text-to-image, image-to-image, inpainting.

Design notes for the 4 GB GTX 1050:
* Weights are loaded in fp16 (half the memory of fp32).
* One base pipeline is kept in RAM; img2img / inpaint pipelines are created
  with `from_pipe`, which reuses the same weights (no extra memory).
* The memory profile decides what lives on the GPU (see engine/memory.py).
  Offload hooks are attached only to the pipeline currently in use.
* On CUDA out-of-memory the engine steps down to a lower profile and retries.
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .. import config  # noqa: F401  (sets HF cache env vars before diffusers import)
import torch
from PIL import Image

from ..device import free_memory, next_lower_profile, resolve_profile
from ..models import catalog, manager
from .memory import apply_profile, detach_hooks, move_to_cpu
from .schedulers import make_scheduler

MAX_SEED = 2**32 - 1
MODES = ("txt2img", "img2img", "inpaint")


@dataclass
class GenerationRequest:
    prompt: str
    negative_prompt: str = ""
    mode: str = "txt2img"  # txt2img | img2img | inpaint
    init_image: Image.Image | None = None
    mask_image: Image.Image | None = None
    strength: float = 0.6
    width: int = 512
    height: int = 512
    steps: int = 25
    guidance: float = 7.0
    sampler: str = "DPM++ 2M Karras"
    seed: int = -1
    batch_size: int = 1
    model: str = "sd15"
    loras: list[tuple[str, float]] = field(default_factory=list)  # (path, weight)
    fast_mode: bool = False  # LCM-LoRA
    tiny_vae: bool = False   # TAESD decoder

    def public_dict(self) -> dict:
        d = asdict(self)
        d.pop("init_image", None)
        d.pop("mask_image", None)
        d["loras"] = [[Path(p).stem, w] for p, w in self.loras]
        return d


@dataclass
class GenerationResult:
    images: list[Image.Image]
    seeds: list[int]
    request: GenerationRequest
    seconds: float
    seconds_per_step: float
    steps_run: int
    profile: str
    peak_vram_gb: float
    warnings: list[str] = field(default_factory=list)


class Cancelled(Exception):
    pass


def snap8(v: int) -> int:
    return max(256, min(1024, int(v) // 8 * 8))


class Generator:
    """Owns the loaded pipeline. Thread-safe via a single lock."""

    def __init__(self, profile: str = "auto"):
        self.requested_profile = profile
        self.profile = resolve_profile(profile)
        self.dtype = self._dtype_for(self.profile)
        self.base = None
        self.model_key: str | None = None
        self._base_scheduler_config: dict | None = None
        self._pipes: dict[str, object] = {}
        self._hooked = None  # pipeline that currently carries offload hooks
        self._vae_full = None
        self._vae_tiny = None
        self._active_loras: tuple = ()
        self._lock = threading.RLock()
        self._cancel = threading.Event()

    @staticmethod
    def _dtype_for(profile: str):
        return torch.float32 if profile == "cpu" else torch.float16

    # ----------------------------------------------------------- loading ---
    def set_profile(self, profile: str) -> str:
        with self._lock:
            new = resolve_profile(profile)
            self.requested_profile = profile
            if self._dtype_for(new) != self.dtype:
                self.dtype = self._dtype_for(new)
                self.profile = new
                if self.model_key:
                    key = self.model_key
                    self.unload()
                    self.load(key)
                return self.profile
            self.profile = new
            self._detach()
            return self.profile

    def load(self, model_key: str) -> None:
        with self._lock:
            if self.model_key == model_key and self.base is not None:
                return
            self.unload()
            from diffusers import StableDiffusionPipeline

            common = dict(dtype=self.dtype, safety_checker=None,
                          requires_safety_checker=False, local_files_only=True)
            if model_key.startswith("file:"):
                f = manager.PATHS.imported / model_key[5:]
                pipe = StableDiffusionPipeline.from_single_file(
                    str(f), config=str(manager.local_path("sd15")), **common)
            else:
                entry = catalog.get(model_key)
                cls = StableDiffusionPipeline
                if entry.pipeline == "sd15_inpaint":
                    from diffusers import StableDiffusionInpaintPipeline as cls
                kw = dict(common)
                if entry.variant:
                    kw["variant"] = entry.variant
                pipe = cls.from_pretrained(str(manager.local_path(model_key)), **kw)
            pipe.set_progress_bar_config(disable=True)
            self.base = pipe
            self._base_scheduler_config = dict(pipe.scheduler.config)
            self._vae_full = pipe.vae
            self.model_key = model_key
            self._pipes = {"base": pipe}
            self._active_loras = ()
            self._activate(pipe)

    def unload(self) -> None:
        with self._lock:
            self._detach()
            self._pipes.clear()
            self.base = None
            self._vae_full = None
            self._vae_tiny = None
            self.model_key = None
            self._active_loras = ()
            free_memory()

    def _detach(self) -> None:
        if self._hooked is not None:
            detach_hooks(self._hooked)
            self._hooked = None
        if self.base is not None:
            detach_hooks(self.base)
            move_to_cpu(self.base)
        for p in self._pipes.values():
            if p is not self.base:
                detach_hooks(p)

    def _activate(self, pipe) -> None:
        if self._hooked is pipe:
            return
        self._detach()
        apply_profile(pipe, self.profile)
        self._hooked = pipe

    @property
    def is_inpaint_model(self) -> bool:
        e = catalog.CATALOG.get(self.model_key or "")
        return bool(e and e.pipeline == "sd15_inpaint")

    def _pipe_for(self, mode: str):
        """Return a pipeline for the mode, sharing weights with the base."""
        if self.is_inpaint_model:
            if mode != "inpaint":
                raise ValueError("The inpainting model only supports the Inpaint mode. "
                                 "Choose Stable Diffusion 1.5 for other modes.")
            return self.base
        if mode == "txt2img":
            return self.base
        if mode not in self._pipes:
            if mode == "inpaint":
                from diffusers import StableDiffusionInpaintPipeline as cls
            else:
                from diffusers import StableDiffusionImg2ImgPipeline as cls
            self._detach()  # from_pipe must not copy live offload hooks
            p = cls.from_pipe(self.base, vae=self._vae_full, dtype=self.dtype)
            p.set_progress_bar_config(disable=True)
            self._pipes[mode] = p
        return self._pipes[mode]

    # ------------------------------------------------------ LoRA & VAE -----
    def _sync_loras(self, req: GenerationRequest) -> None:
        wanted = [(str(p), float(w)) for p, w in req.loras]
        if req.fast_mode:
            lcm = manager.local_path("lcm_lora_sd15") / "pytorch_lora_weights.safetensors"
            wanted.append((str(lcm), 1.0))
        sig = tuple(wanted)
        if sig == self._active_loras:
            return
        self._detach()
        pipe = self.base
        if self._active_loras:
            pipe.unload_lora_weights()
        names, weights = [], []
        for i, (path, w) in enumerate(wanted):
            name = f"lora{i}"
            pipe.load_lora_weights(path, adapter_name=name)
            names.append(name)
            weights.append(w)
        if names:
            pipe.set_adapters(names, adapter_weights=weights)
        self._active_loras = sig

    def _sync_vae(self, tiny: bool) -> None:
        current_tiny = self._vae_tiny is not None and self.base.vae is self._vae_tiny
        if tiny == current_tiny:
            return
        if tiny and self._vae_tiny is None:
            from diffusers import AutoencoderTiny
            self._vae_tiny = AutoencoderTiny.from_pretrained(
                str(manager.local_path("taesd")), dtype=self.dtype,
                local_files_only=True)
        new_vae = self._vae_tiny if tiny else self._vae_full
        self._detach()
        for p in self._pipes.values():
            p.register_modules(vae=new_vae)

    # -------------------------------------------------------- generation ---
    def cancel(self) -> None:
        self._cancel.set()

    def generate(self, req: GenerationRequest,
                 on_step: Callable[[int, int], None] | None = None) -> GenerationResult:
        with self._lock:
            self._cancel.clear()
            self.load(req.model)
            warnings: list[str] = []
            while True:
                try:
                    return self._run(req, on_step, warnings)
                except torch.cuda.OutOfMemoryError:
                    self._detach()
                    free_memory()
                    lower = next_lower_profile(self.profile)
                    if lower is None:
                        raise
                    warnings.append(f"Out of GPU memory in '{self.profile}' profile; "
                                    f"retried with '{lower}'.")
                    self.profile = lower

    def _run(self, req: GenerationRequest, on_step, warnings) -> GenerationResult:
        if req.mode not in MODES:
            raise ValueError(f"Unknown mode {req.mode}")
        entry = catalog.CATALOG.get(req.model)
        fast = req.fast_mode
        if fast and entry is not None and entry.pipeline not in ("sd15", "sd15_inpaint"):
            warnings.append("Fast mode (LCM-LoRA) only works with SD 1.5 models; disabled.")
            fast = False
        req_eff = GenerationRequest(**{**req.__dict__, "fast_mode": fast})

        self._sync_loras(req_eff)
        pipe = self._pipe_for(req.mode)
        self._sync_vae(req.tiny_vae)
        self._activate(pipe)

        base_sched_cfg = self._base_scheduler_config or self.base.scheduler.config
        pipe.scheduler = make_scheduler("LCM" if fast else req.sampler, base_sched_cfg)
        steps = max(1, int(req.steps))
        guidance = float(req.guidance)
        if fast:
            steps = min(max(steps, 2), 12)
            guidance = min(max(guidance, 1.0), 2.0)

        width, height = snap8(req.width), snap8(req.height)
        n = max(1, int(req.batch_size))
        base_seed = (random.randint(0, MAX_SEED) if req.seed is None or int(req.seed) < 0
                     else int(req.seed) % (MAX_SEED + 1))
        seeds = [(base_seed + i) % (MAX_SEED + 1) for i in range(n)]
        gens = [torch.Generator("cpu").manual_seed(s) for s in seeds]

        kwargs = dict(prompt=[req.prompt] * n, negative_prompt=[req.negative_prompt or ""] * n,
                      num_inference_steps=steps, guidance_scale=guidance, generator=gens)
        total = steps
        if req.mode == "txt2img":
            kwargs.update(width=width, height=height)
        else:
            if req.init_image is None:
                raise ValueError("This mode needs an input image.")
            init = req.init_image.convert("RGB").resize((width, height), Image.LANCZOS)
            strength = min(max(float(req.strength), 0.05), 1.0)
            kwargs.update(image=init, strength=strength)
            total = max(1, int(steps * strength))
            if req.mode == "inpaint":
                if req.mask_image is None:
                    raise ValueError("Inpainting needs a mask (paint over the area to change).")
                mask = req.mask_image.convert("L").resize((width, height), Image.NEAREST)
                kwargs.update(mask_image=mask, width=width, height=height)

        def cb(p, i, t, kw):
            if self._cancel.is_set():
                p._interrupt = True
            if on_step:
                on_step(min(i + 1, total), total)
            return kw

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = pipe(**kwargs, callback_on_step_end=cb)
        dt = time.perf_counter() - t0
        if self._cancel.is_set():
            raise Cancelled("Generation cancelled")
        images = list(out.images)
        for i, im in enumerate(images):
            if im.convert("L").getextrema() == (0, 0):
                warnings.append(f"Image {i + 1} is completely black (fp16 overflow).")
        peak = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
        return GenerationResult(images=images, seeds=seeds, request=req, seconds=dt,
                                seconds_per_step=dt / (total * n), steps_run=total,
                                profile=self.profile, peak_vram_gb=peak, warnings=warnings)
