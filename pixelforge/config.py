"""Central configuration: paths and user settings.

Import this module BEFORE diffusers/transformers/huggingface_hub so the
Hugging Face cache is redirected to the PixelForge data directory instead
of the default C:\\Users\\<you>\\.cache folder.

Priority for the data directory:
  1. Environment variable PIXELFORGE_DATA
  2. `data_dir` in config.yaml (project root)
  3. Default D:\\PixelForgeData (falls back to ./data if drive D: is missing)
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.yaml"


def _default_data_dir() -> Path:
    d = Path("D:/PixelForgeData")
    if d.drive and Path(d.drive + "/").exists():
        return d
    return PROJECT_ROOT / "data"


@dataclass
class Settings:
    data_dir: str = ""
    # Memory profile: auto | balanced | low_vram | minimal | cpu
    memory_profile: str = "auto"
    default_model: str = "sd15"
    default_width: int = 512
    default_height: int = 512
    default_steps: int = 25
    default_guidance: float = 7.0
    default_sampler: str = "DPM++ 2M Karras"
    server_port: int = 7860
    open_browser: bool = True
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Settings":
        data = {}
        if CONFIG_FILE.exists():
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        s = cls(**known)
        if os.environ.get("PIXELFORGE_DATA"):
            s.data_dir = os.environ["PIXELFORGE_DATA"]
        if not s.data_dir:
            s.data_dir = str(_default_data_dir())
        return s

    def save(self) -> None:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)


class Paths:
    """All data locations, derived from Settings.data_dir."""

    def __init__(self, data_dir: str | Path):
        self.root = Path(data_dir)
        self.models = self.root / "models"
        self.hf_cache = self.models / "hf"
        self.imported = self.models / "imported"
        self.lora = self.root / "lora"
        self.outputs = self.root / "outputs"
        self.datasets = self.root / "datasets"
        self.checkpoints = self.root / "checkpoints"
        self.history_db = self.outputs / "history.db"

    def ensure(self) -> "Paths":
        for p in (self.models, self.hf_cache, self.imported, self.lora,
                  self.outputs, self.datasets, self.checkpoints):
            p.mkdir(parents=True, exist_ok=True)
        return self


SETTINGS = Settings.load()
PATHS = Paths(SETTINGS.data_dir).ensure()

# Redirect Hugging Face caches into our data directory (must happen before
# huggingface_hub is imported anywhere).
os.environ.setdefault("HF_HOME", str(PATHS.models / "hf_home"))
os.environ.setdefault("HF_HUB_CACHE", str(PATHS.hf_cache))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
