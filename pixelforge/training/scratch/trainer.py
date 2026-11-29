"""Training loop for the from-scratch diffusion model.

Each training step does exactly what the DDPM paper describes:

    1. take a batch of clean images x0 (and labels y, if class-conditional)
    2. pick a random timestep t for every image
    3. make noisy images  x_t = q_sample(x0, t, noise)
    4. ask the UNet to predict `noise` from (x_t, t, y)
    5. loss = mean squared error between predicted and true noise
    6. backpropagate and update the weights

Around that core we add the practical pieces real trainers use:

* **fp16 mixed precision (AMP)** – halves activation memory on the GPU. A
  ``GradScaler`` multiplies the loss before backward so small fp16 gradients
  don't underflow to zero, then un-scales them before the optimizer step.
* **AdamW** optimizer with a short learning-rate warm-up.
* **Gradient clipping** – caps the gradient size to avoid sudden "explosions".
* **EMA weights** – an exponential moving average of the weights. Sampling with
  the EMA copy gives noticeably smoother, better images than the raw weights.
* **Classifier-free guidance dropout** – with probability ``cond_drop_prob`` we
  replace the label with the null class so the model also learns to generate
  unconditionally (needed for CFG at sampling time).
* Periodic **sample grids**, **loss history** (JSON + PNG plot), **checkpoints**
  with full **resume**, a thread-safe **stop flag** and a **progress callback**
  so a GUI can run training in a background thread.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .dataset import ImageFolderDataset, make_synthetic_shapes, tensor_to_pil
from .schedule import NoiseSchedule
from .unet import PRESETS, UNet, build_unet, count_parameters

ProgressCallback = Callable[[int, int, float, dict], None]
CKPT_RE = re.compile(r"ckpt_step(\d+)\.pt$")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    """All knobs for a training run (saved inside every checkpoint)."""

    run_name: str = "shapes_tiny"
    data_dir: str = "synthetic"          # a folder of images, or "synthetic"
    preset: str = "tiny"                 # "tiny" (32 px) or "small" (64 px)
    image_size: int | None = None        # None → preset's resolution
    class_conditional: bool = True       # subfolders = classes
    steps: int = 4000                    # total optimizer steps (resume continues to this)
    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_steps: int = 200
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    cond_drop_prob: float = 0.1          # label dropout for classifier-free guidance
    num_timesteps: int = 1000
    beta_schedule: str = "linear"        # "linear" or "cosine"
    use_amp: bool = True                 # fp16 autocast on CUDA (ignored on CPU)
    device: str = "auto"                 # "auto", "cuda", "cpu"
    num_workers: int = 0                 # 0 is safest on Windows; data is cached in RAM
    hflip: bool = True
    seed: int = 0
    log_every: int = 10
    sample_every: int = 500
    save_every: int = 1000
    keep_last: int = 3                   # how many step checkpoints to keep
    num_sample_images: int = 16
    sample_steps: int = 50               # DDIM steps for preview grids
    sample_guidance: float = 2.0
    synthetic_n: int = 600               # images for the synthetic dataset
    resume: bool = True                  # continue from the latest checkpoint if present
    out_root: str | None = None          # default: PATHS.checkpoints / "scratch"
    model_overrides: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def resolved_image_size(self) -> int:
        return self.image_size or PRESETS[self.preset]["image_size"]


def default_out_root() -> Path:
    from pixelforge.config import PATHS  # imported lazily (it creates data folders)
    return PATHS.checkpoints / "scratch"


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------- #
# Helpers: checkpoints, grids, plots
# --------------------------------------------------------------------------- #
def list_checkpoints(run_dir: str | Path) -> list[Path]:
    """Step checkpoints in ``run_dir`` sorted by step (oldest first)."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return []
    found = [(int(m.group(1)), p) for p in run_dir.glob("ckpt_step*.pt") if (m := CKPT_RE.search(p.name))]
    return [p for _, p in sorted(found)]


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    ckpts = list_checkpoints(run_dir)
    return ckpts[-1] if ckpts else None


def list_runs(out_root: str | Path | None = None) -> list[dict]:
    """Summaries of all runs under ``out_root`` (for a UI dropdown)."""
    root = Path(out_root) if out_root else default_out_root()
    runs = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            ck = latest_checkpoint(d)
            if ck is not None:
                runs.append({"run_name": d.name, "run_dir": str(d), "latest_checkpoint": str(ck),
                             "step": int(CKPT_RE.search(ck.name).group(1))})
    return runs


def make_grid(images: list[Image.Image], nrow: int | None = None, pad: int = 2,
              scale: int = 1) -> Image.Image:
    """Paste PIL images into one grid image (optionally enlarged with ``scale``)."""
    n = len(images)
    nrow = nrow or math.ceil(math.sqrt(n))
    ncol_rows = math.ceil(n / nrow)
    w, h = images[0].size
    w, h = w * scale, h * scale
    grid = Image.new("RGB", (nrow * (w + pad) + pad, ncol_rows * (h + pad) + pad), (40, 40, 40))
    for i, im in enumerate(images):
        if scale != 1:
            im = im.resize((w, h), Image.NEAREST)
        grid.paste(im, (pad + (i % nrow) * (w + pad), pad + (i // nrow) * (h + pad)))
    return grid


def plot_loss(history: list[list[float]], path: str | Path, width: int = 640, height: int = 320) -> Path:
    """Draw a simple loss curve with Pillow (no matplotlib needed)."""
    path = Path(path)
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    m = 40  # margin
    d.rectangle([m, 10, width - 10, height - m], outline="black")
    if len(history) >= 2:
        steps = [h[0] for h in history]
        losses = [h[1] for h in history]
        lo, hi = min(losses), max(losses)
        hi = hi if hi > lo else lo + 1e-6
        s0, s1 = steps[0], max(steps[-1], steps[0] + 1)

        def xy(s, l):
            x = m + (s - s0) / (s1 - s0) * (width - 10 - m)
            y = 10 + (1 - (l - lo) / (hi - lo)) * (height - m - 10)
            return x, y

        d.line([xy(s, l) for s, l in zip(steps, losses)], fill=(30, 90, 200), width=2)
        d.text((2, 10), f"{hi:.3f}", fill="black")
        d.text((2, height - m - 10), f"{lo:.3f}", fill="black")
        d.text((m, height - m + 5), f"step {s0}", fill="black")
        d.text((width - 90, height - m + 5), f"step {steps[-1]}", fill="black")
    d.text((width // 2 - 30, height - 18), "training loss", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# --------------------------------------------------------------------------- #
# Inference helpers (used by the trainer for previews and by the UI)
# --------------------------------------------------------------------------- #
def load_for_inference(ckpt_path: str | Path, device: str | torch.device | None = None,
                       use_ema: bool = True) -> UNet:
    """Load a checkpoint and return the UNet ready for :func:`sample`.

    The returned model has extra attributes: ``schedule`` (NoiseSchedule),
    ``class_names`` (list[str]) and ``meta`` (dict with step/config).
    """
    device = resolve_device(device or "auto") if not isinstance(device, torch.device) else device
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = UNet(**ck["model_config"])
    model.load_state_dict(ck["ema"] if use_ema and ck.get("ema") else ck["model"])
    model.to(device).eval()
    model.schedule = NoiseSchedule(**ck["schedule_config"])
    model.class_names = list(ck.get("class_names") or [])
    model.meta = {"step": ck.get("step"), "config": ck.get("config"), "path": str(ckpt_path)}
    return model


@torch.no_grad()
def sample(model: UNet, n: int = 16, steps: int = 50, sampler: str = "ddim",
           class_label: int | str | list | None = None, guidance: float = 1.0,
           seed: int | None = None, eta: float = 0.0, schedule: NoiseSchedule | None = None,
           progress: Callable[[int, int], None] | None = None) -> list[Image.Image]:
    """Generate ``n`` images. Returns a list of PIL images.

    Args:
        sampler: "ddim" (fast, uses ``steps``) or "ddpm" (all T steps, slow).
        class_label: None → unconditional; int index or class-name string → that
            class for all images; a list → one label per image; "all" → cycle
            through every class.
        guidance: classifier-free guidance scale (1 = off; 2–4 typical).
        seed: for reproducible results (None = random).
    """
    schedule = schedule or getattr(model, "schedule", None) or NoiseSchedule()
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    y = None
    if model.num_classes:
        names = list(getattr(model, "class_names", []) or [])

        def to_idx(lbl):
            if isinstance(lbl, str):
                if lbl not in names:
                    raise ValueError(f"Unknown class {lbl!r}; known: {names}")
                return names.index(lbl)
            if not 0 <= int(lbl) < model.num_classes:
                raise ValueError(f"class index {lbl} out of range 0..{model.num_classes - 1}")
            return int(lbl)

        if class_label == "all":
            y = torch.arange(n) % model.num_classes
        elif isinstance(class_label, (list, tuple)):
            y = torch.tensor([to_idx(c) for c in class_label][:n])
        elif class_label is not None:
            y = torch.full((n,), to_idx(class_label))
        if y is not None:
            y = y.long().to(device)

    gen = torch.Generator().manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
    size = model.config["image_size"]
    shape = (n, model.config["in_channels"], size, size)
    x = schedule.sample(model, shape, sampler=sampler, steps=steps, eta=eta, y=y,
                        guidance=guidance, generator=gen, device=device, progress=progress)
    if was_training:
        model.train()
    return [tensor_to_pil(img) for img in x]


# --------------------------------------------------------------------------- #
# The trainer
# --------------------------------------------------------------------------- #
class ScratchTrainer:
    """Train a diffusion model from scratch.

    Usage::

        trainer = ScratchTrainer(TrainConfig(data_dir="synthetic", steps=3000),
                                 progress_callback=lambda s, T, loss, info: print(s, loss))
        summary = trainer.train()      # blocking; call from a thread in a GUI
        trainer.request_stop()         # from another thread: saves & exits cleanly
    """

    def __init__(self, config: TrainConfig, progress_callback: ProgressCallback | None = None,
                 log_fn: Callable[[str], None] | None = print):
        self.cfg = config
        self.callback = progress_callback
        self.log = log_fn or (lambda *_: None)
        self._stop = threading.Event()
        self.device = resolve_device(config.device)
        self.amp = bool(config.use_amp and self.device.type == "cuda")
        out_root = Path(config.out_root) if config.out_root else default_out_root()
        self.run_dir = out_root / config.run_name
        self.sample_dir = self.run_dir / "samples"
        self.step = 0
        self.loss_history: list[list[float]] = []   # [[step, avg_loss], ...]
        self._setup_done = False

    # ---- public control -------------------------------------------------- #
    def request_stop(self) -> None:
        """Thread-safe: ask the training loop to save a checkpoint and stop."""
        self._stop.set()

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    # ---- setup ----------------------------------------------------------- #
    def _setup(self) -> None:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        size = cfg.resolved_image_size()

        # 1) Data
        data_dir = cfg.data_dir
        if str(data_dir).lower() == "synthetic":
            base = Path(cfg.out_root).parent / "datasets" if cfg.out_root else None
            if base is None:
                from pixelforge.config import PATHS
                base = PATHS.datasets
            data_dir = make_synthetic_shapes(Path(base) / f"synthetic_shapes_{size}px",
                                             n=cfg.synthetic_n, size=size, seed=cfg.seed)
        self.dataset = ImageFolderDataset(data_dir, size, class_conditional=cfg.class_conditional,
                                          hflip=cfg.hflip)
        self.class_names = self.dataset.class_names
        bs = min(cfg.batch_size, len(self.dataset))
        self.loader = DataLoader(self.dataset, batch_size=bs, shuffle=True, drop_last=True,
                                 num_workers=cfg.num_workers, pin_memory=self.device.type == "cuda",
                                 persistent_workers=cfg.num_workers > 0)

        # 2) Model (+ EMA copy) — if resuming, rebuild with the saved architecture
        resume_from = latest_checkpoint(self.run_dir) if cfg.resume else None
        ck = torch.load(resume_from, map_location="cpu", weights_only=False) if resume_from else None
        if ck is not None:
            self.model = UNet(**ck["model_config"])
            if ck.get("class_names") and ck["class_names"] != self.class_names:
                raise ValueError(f"Dataset classes {self.class_names} differ from checkpoint "
                                 f"classes {ck['class_names']}; use a new run name.")
        else:
            self.model = build_unet(cfg.preset, num_classes=self.dataset.num_classes,
                                    image_size=size, **cfg.model_overrides)
        self.model.to(self.device)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)

        # 3) Noise schedule, optimizer, grad scaler
        self.schedule = NoiseSchedule(cfg.num_timesteps, cfg.beta_schedule) if ck is None \
            else NoiseSchedule(**ck["schedule_config"])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                           weight_decay=cfg.weight_decay)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)

        if ck is not None:
            self.model.load_state_dict(ck["model"])
            self.ema.load_state_dict(ck["ema"])
            self.optimizer.load_state_dict(ck["optimizer"])
            if ck.get("scaler") and self.amp:
                self.scaler.load_state_dict(ck["scaler"])
            self.step = int(ck["step"])
            self.loss_history = list(ck.get("loss_history", []))
            self.log(f"Resumed from {resume_from} at step {self.step}")
        self.resumed_from = resume_from

        self.log(f"Dataset: {len(self.dataset)} images from {data_dir}, classes={self.class_names or 'none'}")
        self.log(f"Model: {count_parameters(self.model) / 1e6:.2f} M params, {size}px, device={self.device}, "
                 f"amp={'fp16' if self.amp else 'off'}")
        self._setup_done = True

    # ---- training -------------------------------------------------------- #
    def _batches(self):
        """Loop over the dataset forever (one 'epoch' after another)."""
        while True:
            for batch in self.loader:
                yield batch

    @torch.no_grad()
    def _update_ema(self) -> None:
        # EMA: ema = decay * ema + (1 - decay) * weights. The warm-up formula
        # uses a smaller decay early on so the EMA isn't stuck at random init.
        decay = min(self.cfg.ema_decay, (1 + self.step) / (10 + self.step))
        for e, p in zip(self.ema.parameters(), self.model.parameters()):
            e.lerp_(p.detach(), 1 - decay)
        for e, b in zip(self.ema.buffers(), self.model.buffers()):
            e.copy_(b)

    def _lr_at(self, step: int) -> float:
        if self.cfg.warmup_steps <= 0:
            return self.cfg.lr
        return self.cfg.lr * min(1.0, (step + 1) / self.cfg.warmup_steps)

    def train_step(self, x0: torch.Tensor, y: torch.Tensor | None) -> float:
        """One optimizer step. Returns the loss value."""
        cfg = self.cfg
        x0 = x0.to(self.device, non_blocking=True)
        b = x0.shape[0]
        if y is not None:
            y = y.to(self.device, non_blocking=True)
            # Classifier-free guidance training: hide the label sometimes.
            drop = torch.rand(b, device=self.device) < cfg.cond_drop_prob
            y = torch.where(drop, torch.full_like(y, self.model.null_class), y)

        t = torch.randint(0, self.schedule.num_timesteps, (b,), device=self.device)  # step 2
        noise = torch.randn_like(x0)
        x_t = self.schedule.q_sample(x0, t, noise)                                     # step 3

        for g in self.optimizer.param_groups:
            g["lr"] = self._lr_at(self.step)

        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
            pred = self.model(x_t, t, y)                                               # step 4
        loss = F.mse_loss(pred.float(), noise)                                         # step 5

        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()                                             # step 6
        self.scaler.unscale_(self.optimizer)          # real gradient sizes, for clipping
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.scaler.step(self.optimizer)              # skipped automatically if inf/nan
        self.scaler.update()
        self.step += 1
        self._update_ema()
        return float(loss.detach())

    def save_samples(self) -> Path:
        """Save a grid of images from the EMA model (fixed seed → comparable over time)."""
        n = self.cfg.num_sample_images
        label = "all" if self.model.num_classes else None
        self.ema.class_names = self.class_names
        imgs = sample(self.ema, n=n, steps=self.cfg.sample_steps, sampler="ddim",
                      class_label=label, guidance=self.cfg.sample_guidance if label else 1.0,
                      seed=1234, schedule=self.schedule)
        size = imgs[0].size[0]
        # In class mode, one column per class so each column shows one class.
        nrow = self.model.num_classes if label and self.model.num_classes <= 8 else None
        grid = make_grid(imgs, nrow=nrow, scale=max(1, 64 // size))
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        path = self.sample_dir / f"step_{self.step:07d}.png"
        grid.save(path)
        return path

    def save_checkpoint(self) -> Path:
        """Save everything needed to resume, atomically (write tmp → rename)."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        ck = {
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict() if self.amp else None,
            "step": self.step,
            "config": asdict(self.cfg),
            "model_config": self.model.config,
            "schedule_config": self.schedule.config(),
            "class_names": self.class_names,
            "loss_history": self.loss_history,
        }
        path = self.run_dir / f"ckpt_step{self.step:07d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, path)
        if self.cfg.keep_last > 0:
            for old in list_checkpoints(self.run_dir)[:-self.cfg.keep_last]:
                old.unlink(missing_ok=True)
        with open(self.run_dir / "loss_history.json", "w", encoding="utf-8") as f:
            json.dump({"run_name": self.cfg.run_name, "history": self.loss_history}, f)
        with open(self.run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump({"train": asdict(self.cfg), "model": self.model.config,
                       "schedule": self.schedule.config(), "class_names": self.class_names}, f, indent=2)
        plot_loss(self.loss_history, self.run_dir / "loss.png")
        return path

    def _emit(self, loss: float, info: dict) -> None:
        if self.callback:
            try:
                self.callback(self.step, self.cfg.steps, loss, info)
            except Exception as e:  # a buggy UI callback must not kill training
                self.log(f"progress callback error: {e}")

    def train(self) -> dict:
        """Run (or resume) training until ``cfg.steps`` or :meth:`request_stop`."""
        if not self._setup_done:
            self._setup()
        cfg = self.cfg
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.model.train()
        batches = self._batches()
        window: list[float] = []
        train_time, timed_steps = 0.0, 0
        last_ckpt, last_sample, last_loss = None, None, float("nan")
        start_step = self.step
        stopped = False

        while self.step < cfg.steps:
            if self._stop.is_set():
                stopped = True
                break
            x0, y = next(batches)
            y = y if self.model.num_classes else None
            t0 = time.perf_counter()
            loss = self.train_step(x0, y)
            window.append(loss)

            if self.step % cfg.log_every == 0 or self.step == cfg.steps:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                last_loss = sum(window) / len(window)
                self.loss_history.append([self.step, round(last_loss, 6)])
                window.clear()
            train_time += time.perf_counter() - t0
            timed_steps += 1

            if self.step % cfg.log_every == 0 or self.step == cfg.steps:
                sps = train_time / timed_steps
                info = {"phase": "train", "lr": self._lr_at(self.step), "sec_per_step": sps,
                        "eta_sec": sps * (cfg.steps - self.step), "vram_peak_mb": self._vram_mb()}
                self._emit(last_loss, info)
                if self.step % (cfg.log_every * 10) == 0:
                    self.log(f"step {self.step}/{cfg.steps} loss {last_loss:.4f} "
                             f"{sps:.3f}s/step vram {info['vram_peak_mb']:.0f}MB")

            if cfg.sample_every and self.step % cfg.sample_every == 0:
                last_sample = self.save_samples()
                self._emit(last_loss, {"phase": "sample", "sample_path": str(last_sample)})
            if cfg.save_every and self.step % cfg.save_every == 0:
                last_ckpt = self.save_checkpoint()
                self._emit(last_loss, {"phase": "checkpoint", "checkpoint_path": str(last_ckpt),
                                       "loss_plot_path": str(self.run_dir / "loss.png")})

        if window:  # flush partial log window
            last_loss = sum(window) / len(window)
            self.loss_history.append([self.step, round(last_loss, 6)])
        # Always finish with a checkpoint and a sample grid (unless just saved).
        if self.step > start_step or last_ckpt is None:
            if last_ckpt is None or not last_ckpt.name.endswith(f"{self.step:07d}.pt"):
                last_ckpt = self.save_checkpoint()
            if last_sample is None or not last_sample.name.endswith(f"{self.step:07d}.png"):
                last_sample = self.save_samples()
        summary = {
            "run_dir": str(self.run_dir), "step": self.step, "total_steps": cfg.steps,
            "steps_this_session": self.step - start_step, "final_loss": last_loss,
            "sec_per_step": (train_time / timed_steps) if timed_steps else None,
            "vram_peak_mb": self._vram_mb(), "last_checkpoint": str(last_ckpt) if last_ckpt else None,
            "last_sample": str(last_sample) if last_sample else None,
            "loss_plot": str(self.run_dir / "loss.png"), "stopped": stopped,
            "resumed_from": str(self.resumed_from) if self.resumed_from else None,
        }
        self._emit(last_loss, {"phase": "stopped" if stopped else "done", **summary})
        self.log(f"Finished: {summary}")
        return summary

    def _vram_mb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / 1024**2
