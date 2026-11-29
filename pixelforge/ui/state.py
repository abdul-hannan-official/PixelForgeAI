"""Shared runtime state across PixelForge UI tabs.

Ensures only one heavy GPU workload (inference, scratch training, or LoRA
training) occupies the 4 GB GTX 1050 at any time.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

from ..config import PATHS, SETTINGS
from ..device import free_memory
from ..engine.generator import Generator
from ..history import History


@dataclass
class BackgroundJob:
    name: str
    trainer: object | None = None
    thread: threading.Thread | None = None
    logs: list[str] = field(default_factory=list)
    last_step: int = 0
    total_steps: int = 0
    last_loss: float = float("nan")
    phase: str = "idle"
    sample_path: str | None = None
    loss_plot_path: str | None = None
    checkpoint_path: str | None = None
    error: str | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def append_log(self, msg: str) -> None:
        self.logs.append(str(msg))
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]


class AppState:
    def __init__(self) -> None:
        self.generator = Generator(profile=SETTINGS.memory_profile)
        self.history = History(out_dir=PATHS.outputs)
        self.scratch_job = BackgroundJob(name="scratch")
        self.lora_job = BackgroundJob(name="lora")
        self.lock = threading.Lock()

    def ensure_gpu_free_for_training(self) -> None:
        """Unload inference pipeline so training gets the full 4 GB VRAM."""
        if self.generator.base is not None:
            self.generator.unload()
        free_memory()

    def any_training_running(self) -> bool:
        return self.scratch_job.running or self.lora_job.running
