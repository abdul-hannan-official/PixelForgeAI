"""4 GB VRAM LoRA trainer for Stable Diffusion 1.5 (PEFT + cached latents/embeddings).

How this fits inside 4 GB VRAM (GTX 1050):
  1. Precompute VAE latents for every training image, then UNLOAD the VAE.
  2. Precompute CLIP text embeddings for every caption, then UNLOAD CLIP.
  3. Load ONLY the UNet in fp16 (base weights frozen, ~1.64 GB VRAM).
  4. Attach PEFT LoRA adapters (rank 4-16) to attention projections
     (to_q, to_k, to_v, to_out.0) — trainable weights are cast to fp32 for
     stable GradScaler updates (~6-25 MB total, so AdamW states are tiny).
  5. Enable gradient checkpointing + batch_size=1 + gradient accumulation.
  6. Export a standard diffusers-compatible `.safetensors` LoRA directly into
     ``PATHS.lora / "trained"`` so the Generate tab can load it immediately.
"""
from __future__ import annotations

import json
import math
import random
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from ... import config as _pf_cfg  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ...device import free_memory
from ...models import catalog, manager
from ..scratch.dataset import IMG_EXTS, load_and_resize
from ..scratch.trainer import plot_loss

ProgressCallback = Callable[[int, int, float, dict], None]


@dataclass
class LoRAConfig:
    run_name: str = "my_style_lora"
    data_dir: str = ""                 # folder of images (optional .txt sidecar captions)
    base_model: str = "sd15"           # catalog key (must be downloaded)
    instance_prompt: str = "a photo in sks style"
    resolution: int = 384              # 384 recommended on 4 GB; 512 experimental
    rank: int = 4                      # 4-16; lower = smaller & faster
    alpha: int = 4
    steps: int = 200
    grad_accum: int = 4                # effective batch size = grad_accum
    lr: float = 1e-4
    grad_clip: float = 1.0
    snr_gamma: float = 5.0             # min-SNR weighting (0 disables)
    seed: int = 42
    save_every: int = 100
    log_every: int = 10
    device: str = "auto"               # auto | cuda | cpu
    out_root: str | None = None        # checkpoints dir (default PATHS.checkpoints/lora)
    lora_out_dir: str | None = None    # exported .safetensors dir (default PATHS.lora/trained)


def _discover_pairs(data_dir: Path, fallback_prompt: str) -> list[tuple[Path, str]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Training folder not found: {data_dir}")
    imgs = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise ValueError(f"No images found in {data_dir}")
    pairs = []
    for p in imgs:
        txt = p.with_suffix(".txt")
        caption = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
        pairs.append((p, caption or fallback_prompt))
    return pairs


def _pil_to_sd_tensor(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


class LoRATrainer:
    """Train a lightweight SD 1.5 UNet LoRA within a 4 GB VRAM budget."""

    def __init__(self, cfg: LoRAConfig, progress_callback: ProgressCallback | None = None,
                 log_fn: Callable[[str], None] | None = print):
        self.cfg = cfg
        self.callback = progress_callback
        self.log = log_fn or (lambda *_: None)
        self._stop = threading.Event()
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
        )
        self.use_cuda = self.device.type == "cuda"
        self.base_dtype = torch.float16 if self.use_cuda else torch.float32

        from ...config import PATHS
        self.run_dir = Path(cfg.out_root or (PATHS.checkpoints / "lora")) / cfg.run_name
        self.export_dir = Path(cfg.lora_out_dir or (PATHS.lora / "trained"))
        self.loss_history: list[list[float]] = []

    def request_stop(self) -> None:
        self._stop.set()

    def _emit(self, step: int, loss: float, info: dict) -> None:
        if self.callback:
            try:
                self.callback(step, self.cfg.steps, loss, info)
            except Exception as exc:
                self.log(f"progress callback error: {exc}")

    def _variant(self) -> str | None:
        e = catalog.CATALOG.get(self.cfg.base_model)
        return e.variant if e else None

    @torch.no_grad()
    def _precompute_latents(self, model_path: Path, pairs: list[tuple[Path, str]]) -> list[torch.Tensor]:
        from diffusers import AutoencoderKL

        self.log(f"[1/3] Encoding {len(pairs)} images at {self.cfg.resolution}×{self.cfg.resolution} with VAE...")
        vae = AutoencoderKL.from_pretrained(
            str(model_path), subfolder="vae", variant=self._variant(),
            dtype=self.base_dtype, local_files_only=True,
        ).to(self.device).eval()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
        scale = float(getattr(vae.config, "scaling_factor", 0.18215))

        latents: list[torch.Tensor] = []
        for path, _ in pairs:
            im = load_and_resize(path, self.cfg.resolution)
            x = _pil_to_sd_tensor(im).to(self.device, dtype=self.base_dtype)
            lat = vae.encode(x).latent_dist.sample() * scale
            latents.append(lat.detach().cpu())

        del vae
        free_memory()
        return latents

    @torch.no_grad()
    def _precompute_embeddings(self, model_path: Path, captions: list[str]) -> dict[str, torch.Tensor]:
        from transformers import CLIPTextModel, CLIPTokenizer

        unique = sorted(set(captions))
        self.log(f"[2/3] Encoding {len(unique)} unique caption(s) with CLIP text encoder...")
        tok = CLIPTokenizer.from_pretrained(str(model_path), subfolder="tokenizer", local_files_only=True)
        enc = CLIPTextModel.from_pretrained(
            str(model_path), subfolder="text_encoder", variant=self._variant(),
            dtype=self.base_dtype, local_files_only=True,
        ).to(self.device).eval()

        cache: dict[str, torch.Tensor] = {}
        for cap in unique:
            ids = tok(cap, padding="max_length", truncation=True,
                      max_length=tok.model_max_length, return_tensors="pt").input_ids.to(self.device)
            emb = enc(ids)[0].detach().cpu()
            cache[cap] = emb

        del enc, tok
        free_memory()
        return cache

    def _export_lora(self, unet, out_dir: Path, filename: str) -> Path:
        from diffusers import StableDiffusionPipeline
        from peft.utils import get_peft_model_state_dict

        out_dir.mkdir(parents=True, exist_ok=True)
        state_dict = get_peft_model_state_dict(unet)
        # Convert keys cleanly to fp16 safetensors in diffusers LoRA format
        state_dict = {k: v.detach().to(dtype=torch.float16, device="cpu") for k, v in state_dict.items()}
        StableDiffusionPipeline.save_lora_weights(
            save_directory=str(out_dir),
            unet_lora_layers=state_dict,
            weight_name=filename,
            safe_serialization=True,
        )
        return out_dir / filename

    def train(self) -> dict:
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig as PeftLoraConfig

        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        res = max(256, min(512, int(cfg.resolution) // 8 * 8))
        cfg.resolution = res

        model_path = manager.local_path(cfg.base_model)
        pairs = _discover_pairs(Path(cfg.data_dir), cfg.instance_prompt)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._emit(0, float("nan"), {"phase": "precompute"})

        latents = self._precompute_latents(model_path, pairs)
        emb_cache = self._precompute_embeddings(model_path, [c for _, c in pairs])
        captions = [c for _, c in pairs]

        self.log(f"[3/3] Loading SD 1.5 UNet ({self.base_dtype}) + LoRA rank={cfg.rank}...")
        unet = UNet2DConditionModel.from_pretrained(
            str(model_path), subfolder="unet", variant=self._variant(),
            dtype=self.base_dtype, local_files_only=True,
        )
        unet.requires_grad_(False)
        unet.enable_gradient_checkpointing()
        unet.to(self.device)

        lora_cfg = PeftLoraConfig(
            r=int(cfg.rank),
            lora_alpha=int(cfg.alpha),
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
        unet.add_adapter(lora_cfg)

        # Keep trainable LoRA weights in fp32 so GradScaler can unscale safely
        trainable = []
        for p in unet.parameters():
            if p.requires_grad:
                p.data = p.data.float()
                trainable.append(p)
        n_train = sum(p.numel() for p in trainable)
        self.log(f"Trainable LoRA parameters: {n_train / 1e6:.2f} M "
                 f"(~{n_train * 12 / 1024**2:.1f} MB weights+AdamW)")

        noise_scheduler = DDPMScheduler.from_pretrained(
            str(model_path), subfolder="scheduler", local_files_only=True
        )
        alphas_cumprod = noise_scheduler.alphas_cumprod.to(self.device)
        optimizer = torch.optim.AdamW(trainable, lr=float(cfg.lr), weight_decay=1e-2)
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_cuda)

        if self.use_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

        unet.train()
        grad_accum = max(1, int(cfg.grad_accum))
        window: list[float] = []
        last_loss = float("nan")
        stopped = False
        t_total = 0.0
        step = 0

        while step < cfg.steps:
            if self._stop.is_set():
                stopped = True
                break
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(grad_accum):
                idx = random.randrange(len(latents))
                lat = latents[idx].to(self.device, dtype=self.base_dtype)
                enc_hid = emb_cache[captions[idx]].to(self.device, dtype=self.base_dtype)

                noise = torch.randn_like(lat)
                t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,),
                                  device=self.device, dtype=torch.long)
                noisy = noise_scheduler.add_noise(lat, noise, t)

                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_cuda):
                    pred = unet(noisy, t, encoder_hidden_states=enc_hid).sample

                per_el = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
                if cfg.snr_gamma and cfg.snr_gamma > 0:
                    ab = alphas_cumprod[t]
                    snr = ab / (1.0 - ab).clamp(min=1e-6)
                    w = torch.minimum(snr, torch.full_like(snr, float(cfg.snr_gamma))) / snr.clamp(min=1e-6)
                    loss = (per_el * w).mean() / grad_accum
                else:
                    loss = per_el.mean() / grad_accum

                scaler.scale(loss).backward()
                accum_loss += float(loss.detach())

            scaler.unscale_(optimizer)
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, float(cfg.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            if self.use_cuda:
                torch.cuda.synchronize()

            t_total += time.perf_counter() - t0
            step += 1
            window.append(accum_loss)

            if step % cfg.log_every == 0 or step == cfg.steps:
                last_loss = sum(window) / len(window)
                self.loss_history.append([step, round(last_loss, 6)])
                window.clear()
                sps = t_total / step
                vram = (torch.cuda.max_memory_allocated(self.device) / 1024**2) if self.use_cuda else 0.0
                self.log(f"step {step}/{cfg.steps}  loss={last_loss:.4f}  {sps:.2f}s/step  peak_vram={vram:.0f}MB")
                self._emit(step, last_loss, {
                    "phase": "train", "sec_per_step": sps, "vram_peak_mb": vram,
                    "eta_sec": sps * (cfg.steps - step),
                })

            if cfg.save_every and step % cfg.save_every == 0 and step < cfg.steps:
                ck = self._export_lora(unet, self.run_dir, f"{cfg.run_name}_step{step:05d}.safetensors")
                plot_loss(self.loss_history, self.run_dir / "loss.png")
                self._emit(step, last_loss, {"phase": "checkpoint", "checkpoint_path": str(ck),
                                             "loss_plot_path": str(self.run_dir / "loss.png")})

        if window:
            last_loss = sum(window) / len(window)
            self.loss_history.append([step, round(last_loss, 6)])

        final_name = f"{cfg.run_name}.safetensors"
        final_lora = self._export_lora(unet, self.export_dir, final_name)
        plot_loss(self.loss_history, self.run_dir / "loss.png")
        (self.run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        (self.run_dir / "loss_history.json").write_text(
            json.dumps({"run_name": cfg.run_name, "history": self.loss_history}), encoding="utf-8"
        )

        peak_mb = (torch.cuda.max_memory_allocated(self.device) / 1024**2) if self.use_cuda else 0.0
        del unet, optimizer, scaler, latents, emb_cache
        free_memory()

        summary = {
            "run_name": cfg.run_name,
            "step": step,
            "total_steps": cfg.steps,
            "final_loss": last_loss,
            "sec_per_step": (t_total / step) if step else 0.0,
            "vram_peak_mb": round(peak_mb, 1),
            "lora_path": str(final_lora),
            "loss_plot": str(self.run_dir / "loss.png"),
            "stopped": stopped,
            "trainable_params": n_train,
        }
        self._emit(step, last_loss, {"phase": "stopped" if stopped else "done", **summary})
        self.log(f"Finished LoRA training -> {final_lora} (peak VRAM {peak_mb:.0f} MB)")
        return summary
