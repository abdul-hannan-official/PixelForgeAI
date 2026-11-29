"""Model management: explicit downloads, local status, imports.

Nothing here downloads automatically - `download()` must be called with
`confirm=True`, which the UI only does after the user clicks a button that
shows the download size.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from ..config import PATHS  # sets HF cache env vars first
from . import catalog
from .catalog import CatalogEntry


@dataclass
class LocalModel:
    key: str
    name: str
    kind: str
    path: Path
    source: str  # "catalog" | "imported" | "trained"


def _snapshot_path(entry: CatalogEntry) -> Path | None:
    """Return the local snapshot folder if all required files are present."""
    from huggingface_hub import snapshot_download
    try:
        p = Path(snapshot_download(entry.repo_id, allow_patterns=entry.allow_patterns,
                                   cache_dir=str(PATHS.hf_cache), local_files_only=True))
    except Exception:
        return None
    if not _complete(entry, p):
        return None
    return p


def _complete(entry: CatalogEntry, p: Path) -> bool:
    for pat in entry.allow_patterns:
        if "*" in pat:
            parent = p / Path(pat).parent
            if not parent.exists() or not any(parent.glob(Path(pat).name)):
                return False
        elif not (p / pat).exists():
            return False
    return True


def is_downloaded(key: str) -> bool:
    return _snapshot_path(catalog.get(key)) is not None


def local_path(key: str) -> Path:
    p = _snapshot_path(catalog.get(key))
    if p is None:
        raise FileNotFoundError(
            f"Model '{key}' is not downloaded. Open the Models tab to download it.")
    return p


def download(key: str, confirm: bool = False, progress=None) -> Path:
    """Download a catalog model. Requires confirm=True (explicit user approval)."""
    entry = catalog.get(key)
    if not confirm:
        raise PermissionError(
            f"Download of {entry.name} (~{entry.size_gb} GB) requires explicit confirmation.")
    free_gb = shutil.disk_usage(PATHS.root).free / 1024**3
    if free_gb < entry.size_gb + 1.0:
        raise OSError(f"Not enough disk space in {PATHS.root}: {free_gb:.1f} GB free, "
                      f"need ~{entry.size_gb + 1:.1f} GB.")
    from huggingface_hub import snapshot_download
    if progress:
        progress(0, f"Downloading {entry.name} (~{entry.size_gb} GB)...")
    p = Path(snapshot_download(entry.repo_id, allow_patterns=entry.allow_patterns,
                               cache_dir=str(PATHS.hf_cache)))
    if not _complete(entry, p):
        raise RuntimeError(f"Download of {entry.name} finished but files are missing in {p}")
    if progress:
        progress(1, f"{entry.name} ready.")
    return p


def delete(key: str) -> None:
    """Remove a downloaded catalog model from the PixelForge cache only."""
    entry = catalog.get(key)
    repo_dir = PATHS.hf_cache / ("models--" + entry.repo_id.replace("/", "--"))
    if repo_dir.exists() and PATHS.hf_cache in repo_dir.parents:
        shutil.rmtree(repo_dir)


def disk_usage_gb(key: str) -> float:
    entry = catalog.get(key)
    repo_dir = PATHS.hf_cache / ("models--" + entry.repo_id.replace("/", "--"))
    if not repo_dir.exists():
        return 0.0
    return sum(f.stat().st_size for f in (repo_dir / "blobs").glob("*") if f.is_file()) / 1024**3


# ---------------------------------------------------------------- imports ---
def import_checkpoint(src: str | Path) -> Path:
    """Copy a single-file SD 1.5 checkpoint (.safetensors) into the data dir.

    The original file is never modified or moved.
    """
    src = Path(src)
    if src.suffix.lower() != ".safetensors":
        raise ValueError("Only .safetensors checkpoints are supported (safe format).")
    dst = PATHS.imported / src.name
    if dst.exists():
        raise FileExistsError(f"{dst.name} is already imported.")
    shutil.copy2(src, dst)
    return dst


def import_lora(src: str | Path) -> Path:
    src = Path(src)
    if src.suffix.lower() != ".safetensors":
        raise ValueError("Only .safetensors LoRA files are supported.")
    dst = PATHS.lora / src.name
    if dst.exists():
        raise FileExistsError(f"{dst.name} already exists in the LoRA folder.")
    shutil.copy2(src, dst)
    return dst


def list_base_models() -> list[LocalModel]:
    """All usable base pipelines: downloaded catalog entries + imported files."""
    out: list[LocalModel] = []
    for e in catalog.by_kind("pipeline"):
        p = _snapshot_path(e)
        if p:
            out.append(LocalModel(e.key, e.name, "pipeline", p, "catalog"))
    for f in sorted(PATHS.imported.glob("*.safetensors")):
        out.append(LocalModel(f"file:{f.name}", f"{f.stem} (imported)", "pipeline", f, "imported"))
    return out


def list_loras() -> list[LocalModel]:
    """User LoRAs (trained or imported) in the lora folder; excludes LCM helper."""
    out = []
    for f in sorted(PATHS.lora.rglob("*.safetensors")):
        out.append(LocalModel(f"lora:{f.relative_to(PATHS.lora).as_posix()}", f.stem,
                              "lora", f, "trained" if "trained" in f.parts else "imported"))
    return out
