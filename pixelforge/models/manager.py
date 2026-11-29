"""Model management: explicit downloads, resumability, progress, integrity checks, imports.

Safety guarantees:
* Nothing downloads automatically — ``download()`` requires ``confirm=True``.
* All Hugging Face downloads are stored under ``PATHS.hf_cache``
  (default ``D:\\PixelForgeData\\models\\hf``), never inside the git repo.
* Downloads use ``force_download=False`` so ``huggingface_hub`` automatically
  resumes partial ``.incomplete`` files across interruptions.
* Live byte/file progress is forwarded to ``progress(fraction, message)``.
* ``verify_integrity()`` checks file completeness, JSON syntax, ``safetensors``
  header validity, and (optionally) exact SHA-256 digests against the manifest
  or HF Hub LFS blob hashes.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import PATHS  # sets HF cache env vars first
from . import catalog
from .catalog import CatalogEntry

ProgressFn = Callable[[float, str], None]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MANIFEST_NAME = ".pixelforge_manifest.json"


@dataclass
class LocalModel:
    key: str
    name: str
    kind: str
    path: Path
    source: str  # "catalog" | "imported" | "trained"


@dataclass
class RemoteFileInfo:
    rfilename: str
    size: int
    sha256: str | None = None


@dataclass
class RemoteModelInfo:
    key: str
    name: str
    repo_id: str
    revision: str
    gated: bool
    private: bool
    license: str
    files: list[RemoteFileInfo]
    total_bytes: int
    destination: Path

    @property
    def total_gib(self) -> float:
        return self.total_bytes / 1024**3

    @property
    def total_gb(self) -> float:
        return self.total_bytes / 1e9


@dataclass
class IntegrityReport:
    ok: bool
    path: Path | None
    files_checked: int = 0
    total_bytes: int = 0
    safetensors_checked: int = 0
    sha256_checked: int = 0
    errors: list[str] = field(default_factory=list)


def _repo_cache_dir(entry: CatalogEntry) -> Path:
    return PATHS.hf_cache / ("models--" + entry.repo_id.replace("/", "--"))


def _manifest_path(entry: CatalogEntry) -> Path:
    return _repo_cache_dir(entry) / MANIFEST_NAME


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


def _matched_files(entry: CatalogEntry, root: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for pat in entry.allow_patterns:
        if "*" in pat:
            parent = root / Path(pat).parent
            if parent.exists():
                for f in sorted(parent.glob(Path(pat).name)):
                    if f.is_file() and f not in seen:
                        found.append(f)
                        seen.add(f)
        else:
            f = root / pat
            if f.is_file() and f not in seen:
                found.append(f)
                seen.add(f)
    return found


def _complete(entry: CatalogEntry, p: Path) -> bool:
    for pat in entry.allow_patterns:
        if "*" in pat:
            parent = p / Path(pat).parent
            if not parent.exists() or not any(f.is_file() and f.stat().st_size > 0
                                              for f in parent.glob(Path(pat).name)):
                return False
        else:
            f = p / pat
            if not f.is_file() or f.stat().st_size == 0:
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


def list_incomplete(key: str) -> list[Path]:
    """Return any partial ``.incomplete`` blob files waiting to be resumed."""
    blobs = _repo_cache_dir(catalog.get(key)) / "blobs"
    if not blobs.is_dir():
        return []
    return sorted(p for p in blobs.glob("*.incomplete") if p.is_file())


def inspect_remote(key: str) -> RemoteModelInfo:
    """Query Hugging Face Hub metadata ONLY (downloads zero weight files)."""
    from huggingface_hub import HfApi
    entry = catalog.get(key)
    info = HfApi().model_info(entry.repo_id, files_metadata=True)
    card = getattr(info, "card_data", None)
    lic = (getattr(card, "license_name", None) or getattr(card, "license", None)
           or entry.license)
    files: list[RemoteFileInfo] = []
    for s in info.siblings or []:
        if any(fnmatch.fnmatch(s.rfilename, pat) for pat in entry.allow_patterns):
            lfs = getattr(s, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs else None
            files.append(RemoteFileInfo(rfilename=s.rfilename, size=int(s.size or 0), sha256=sha))
    files.sort(key=lambda f: f.rfilename)
    return RemoteModelInfo(
        key=entry.key,
        name=entry.name,
        repo_id=entry.repo_id,
        revision=str(getattr(info, "sha", "") or ""),
        gated=bool(getattr(info, "gated", False)),
        private=bool(getattr(info, "private", False)),
        license=str(lic or entry.license),
        files=files,
        total_bytes=sum(f.size for f in files),
        destination=_repo_cache_dir(entry),
    )


def _make_progress_tqdm(progress: ProgressFn, label: str):
    """Build a ``huggingface_hub``-compatible tqdm class that relays live progress."""
    from huggingface_hub.utils import tqdm as hf_tqdm

    lock = threading.Lock()
    state = {"last_frac": -1.0}

    class _RelayTqdm(hf_tqdm):
        def __init__(self, *args, **kwargs):
            self._pf_name = kwargs.get("name") or ""
            self._pf_unit = kwargs.get("unit") or ""
            self._pf_n = float(kwargs.get("initial") or 0)
            super().__init__(*args, **kwargs)

        def _relay(self):
            total = self.total or 0
            if total <= 0:
                return
            current = max(float(getattr(self, "n", 0) or 0), self._pf_n)
            # Report byte-level progress bars (or file-count bar if no bytes yet).
            if self._pf_unit == "B" or "snapshot_download" in self._pf_name:
                frac = min(max(current / total, 0.0), 1.0)
                with lock:
                    if frac < 1.0 and abs(frac - state["last_frac"]) < 0.01:
                        return
                    state["last_frac"] = frac
                if self._pf_unit == "B":
                    msg = (f"{label}: {current / 1024**2:.1f} / {total / 1024**2:.1f} MiB "
                           f"({frac * 100:.0f}%)")
                else:
                    msg = f"{label}: {int(current)}/{int(total)} files"
                progress(frac, msg)

        def update(self, n=1):
            if n:
                self._pf_n += float(n)
            res = super().update(n)
            self._relay()
            return res

        def refresh(self, *args, **kwargs):
            res = super().refresh(*args, **kwargs)
            self._relay()
            return res

    return _RelayTqdm


def download(key: str, confirm: bool = False, progress: ProgressFn | None = None,
             verify_hashes: bool = False, max_workers: int = 4) -> Path:
    """Download a catalog model with resumability, progress reporting & integrity verification.

    Requires ``confirm=True`` (explicit user approval). Interrupted downloads
    automatically resume from partial ``.incomplete`` blobs on subsequent calls.
    """
    entry = catalog.get(key)
    if not confirm:
        raise PermissionError(
            f"Download of {entry.name} (~{entry.size_gb:.2f} GB) requires explicit confirmation.")
    free_gb = shutil.disk_usage(PATHS.root).free / 1024**3
    required_gb = entry.size_gb + 1.0  # 1 GB safety headroom
    if free_gb < required_gb:
        raise OSError(f"Not enough disk space in {PATHS.root}: {free_gb:.1f} GB free, "
                      f"need ~{required_gb:.1f} GB.")

    from huggingface_hub import snapshot_download

    resumed = len(list_incomplete(key))
    if progress:
        verb = "Resuming" if resumed else "Downloading"
        progress(0.0, f"{verb} {entry.name} (~{entry.size_gb:.2f} GB) into {PATHS.models}...")

    # Capture remote manifest (sizes & LFS sha256 hashes) if reachable.
    remote: RemoteModelInfo | None = None
    try:
        remote = inspect_remote(key)
    except Exception:
        remote = None

    kw: dict = dict(
        allow_patterns=entry.allow_patterns,
        cache_dir=str(PATHS.hf_cache),
        force_download=False,  # preserves automatic resume of .incomplete blobs
        max_workers=max_workers,
    )
    if progress:
        kw["tqdm_class"] = _make_progress_tqdm(progress, entry.name)

    p = Path(snapshot_download(entry.repo_id, **kw))

    if remote is not None:
        _write_manifest(entry, remote)

    if progress:
        progress(0.99, f"Verifying integrity of {entry.name}...")
    report = verify_integrity(key, snapshot_dir=p, check_hashes=verify_hashes)
    if not report.ok:
        raise RuntimeError(
            f"Integrity check failed for {entry.name}: {'; '.join(report.errors)}")
    if progress:
        progress(1.0, f"{entry.name} verified ({report.files_checked} files, "
                      f"{report.total_bytes / 1024**2:.1f} MiB).")
    return p


def _write_manifest(entry: CatalogEntry, remote: RemoteModelInfo) -> Path:
    mpath = _manifest_path(entry)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": entry.key,
        "repo_id": entry.repo_id,
        "revision": remote.revision,
        "files": {f.rfilename: {"size": f.size, "sha256": f.sha256} for f in remote.files},
    }
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return mpath


def _load_manifest(entry: CatalogEntry) -> dict[str, dict]:
    mpath = _manifest_path(entry)
    if not mpath.is_file():
        return {}
    try:
        with open(mpath, "r", encoding="utf-8") as f:
            return json.load(f).get("files", {})
    except Exception:
        return {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_integrity(key: str, snapshot_dir: Path | None = None,
                     check_hashes: bool = False,
                     expected_files: dict[str, dict] | None = None) -> IntegrityReport:
    """Verify a downloaded catalog model's completeness and file integrity.

    Checks:
    1. Every pattern in ``entry.allow_patterns`` resolves to non-empty file(s).
    2. Every ``.json`` file parses cleanly.
    3. Every ``.safetensors`` file opens cleanly with ``safetensors.safe_open``
       (validates header JSON, tensor metadata, and file byte bounds).
    4. Expected byte sizes (when manifest or ``expected_files`` is available).
    5. Full SHA-256 digest verification when ``check_hashes=True`` (against
       manifest/``expected_files`` or HF Hub LFS blob filename ``blobs/<sha256>``).
    """
    entry = catalog.get(key)
    root = snapshot_dir or _snapshot_path(entry)
    if root is None or not root.is_dir():
        return IntegrityReport(ok=False, path=root, errors=[f"Model '{key}' is not downloaded."])

    errors: list[str] = []
    for pat in entry.allow_patterns:
        if "*" in pat:
            parent = root / Path(pat).parent
            hits = [f for f in parent.glob(Path(pat).name) if f.is_file()] if parent.exists() else []
            if not hits:
                errors.append(f"Missing required files matching '{pat}'")
        elif not (root / pat).is_file():
            errors.append(f"Missing required file '{pat}'")

    manifest = expected_files if expected_files is not None else _load_manifest(entry)
    files = _matched_files(entry, root)
    total_bytes = 0
    st_checked = 0
    sha_checked = 0

    for f in files:
        rel = f.relative_to(root).as_posix()
        size = f.stat().st_size
        total_bytes += size
        if size == 0:
            errors.append(f"Empty file: {rel}")
            continue

        exp = manifest.get(rel)
        if exp and exp.get("size") is not None and size != int(exp["size"]):
            errors.append(f"Size mismatch for {rel}: got {size}, expected {exp['size']}")

        if f.suffix.lower() == ".json":
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    json.load(fh)
            except Exception as e:
                errors.append(f"Corrupt JSON {rel}: {e}")
        elif f.suffix.lower() == ".safetensors":
            try:
                from safetensors import safe_open
                with safe_open(str(f), framework="pt") as sf:
                    keys = list(sf.keys())
                if not keys:
                    errors.append(f"Empty safetensors archive: {rel}")
                else:
                    st_checked += 1
            except Exception as e:
                errors.append(f"Corrupt safetensors {rel}: {e}")

        if check_hashes:
            expected_sha = exp.get("sha256") if exp else None
            if not expected_sha:
                # HF cache stores LFS files at blobs/<64-hex-sha256>
                resolved_name = f.resolve().name
                if _SHA256_RE.match(resolved_name):
                    expected_sha = resolved_name
            if expected_sha:
                actual_sha = _sha256_file(f)
                sha_checked += 1
                if actual_sha.lower() != expected_sha.lower():
                    errors.append(
                        f"SHA-256 mismatch for {rel}: got {actual_sha[:12]}..., "
                        f"expected {expected_sha[:12]}..."
                    )

    return IntegrityReport(
        ok=len(errors) == 0 and len(files) > 0,
        path=root,
        files_checked=len(files),
        total_bytes=total_bytes,
        safetensors_checked=st_checked,
        sha256_checked=sha_checked,
        errors=errors,
    )


def delete(key: str) -> None:
    """Remove a downloaded catalog model from the PixelForge cache only."""
    entry = catalog.get(key)
    repo_dir = _repo_cache_dir(entry)
    if repo_dir.exists() and PATHS.hf_cache.resolve() in repo_dir.resolve().parents:
        shutil.rmtree(repo_dir)


def disk_usage_gb(key: str) -> float:
    repo_dir = _repo_cache_dir(catalog.get(key))
    if not repo_dir.exists():
        return 0.0
    total = 0
    seen_real: set[Path] = set()
    for sub in ("blobs", "snapshots"):
        d = repo_dir / sub
        if not d.is_dir():
            continue
        for f in d.rglob("*"):
            if f.is_file():
                real = f.resolve()
                if real not in seen_real:
                    seen_real.add(real)
                    total += real.stat().st_size
    return total / 1024**3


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
