"""Datasets for from-scratch training.

* :class:`ImageFolderDataset` – loads every image under a folder (recursively).
  In class-conditional mode, each *top-level subfolder* is one class:

      my_data/
        cats/  001.jpg 002.png ...
        dogs/  a.jpg  b/c.jpg ...     (nested folders still count as "dogs")

* :func:`make_synthetic_shapes` – draws a tiny dataset of coloured circles,
  squares and triangles so you can see a model learn in minutes without
  collecting any data.

Images are converted to tensors in the range [-1, 1] because the diffusion
noise is a standard Gaussian centred at 0; keeping data around 0 too makes
the maths balanced.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff"}


def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def load_and_resize(path: Path, size: int) -> Image.Image:
    """Open an image, convert to RGB, resize the SHORT side to ``size`` and
    centre-crop to a ``size`` x ``size`` square."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = size / min(w, h)
        nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
        im = im.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - size) // 2, (nh - size) // 2
        return im.crop((left, top, left + size, top + size))


def pil_to_tensor(im: Image.Image) -> torch.Tensor:
    """PIL RGB image → float tensor [3, H, W] in [-1, 1]."""
    arr = np.asarray(im, dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    """Float tensor [3, H, W] in [-1, 1] → PIL RGB image."""
    arr = ((x.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(arr.permute(1, 2, 0).numpy())


class ImageFolderDataset(Dataset):
    """Recursive image-folder dataset.

    Args:
        root: folder containing images (or class subfolders).
        image_size: output resolution (square).
        class_conditional: if True, top-level subfolders become class labels and
            ``__getitem__`` returns ``(image, label)``; otherwise label is -1.
        hflip: random horizontal flip (cheap data augmentation that doubles
            the effective dataset for most subjects).
        cache: keep decoded, resized images in RAM (uint8). With small images
            this is tiny (600 × 32×32×3 ≈ 1.8 MB) and makes training much faster.
            ``None`` = automatic (cache if it would use < 2 GB).
    """

    def __init__(self, root: str | Path, image_size: int = 32, class_conditional: bool = False,
                 hflip: bool = True, cache: bool | None = None):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset folder not found: {self.root}")
        self.image_size = image_size
        self.hflip = hflip
        self.class_conditional = class_conditional

        self.samples: list[tuple[Path, int]] = []
        self.class_names: list[str] = []
        if class_conditional:
            subdirs = sorted(d for d in self.root.iterdir() if d.is_dir() and _list_images(d))
            if not subdirs:
                raise ValueError(
                    f"Class-conditional training needs class subfolders in {self.root} "
                    "(e.g. data/cats, data/dogs). Disable class conditioning instead.")
            self.class_names = [d.name for d in subdirs]
            for label, d in enumerate(subdirs):
                self.samples += [(p, label) for p in _list_images(d)]
        else:
            self.samples = [(p, -1) for p in _list_images(self.root)]
        if not self.samples:
            raise ValueError(f"No images ({', '.join(sorted(IMG_EXTS))}) found in {self.root}")

        est_bytes = len(self.samples) * image_size * image_size * 3
        self.cache_enabled = (est_bytes < 2 * 1024**3) if cache is None else cache
        self._cache: torch.Tensor | None = None
        if self.cache_enabled:
            arrs = [np.asarray(load_and_resize(p, image_size), dtype=np.uint8) for p, _ in self.samples]
            self._cache = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()  # [N,3,H,W] uint8

    @property
    def num_classes(self) -> int | None:
        return len(self.class_names) if self.class_conditional else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if self._cache is not None:
            x = self._cache[idx].float() / 127.5 - 1.0
        else:
            x = pil_to_tensor(load_and_resize(self.samples[idx][0], self.image_size))
        if self.hflip and random.random() < 0.5:
            x = x.flip(-1)  # mirror left↔right
        return x, self.samples[idx][1]


# --------------------------------------------------------------------------- #
# Synthetic demo dataset
# --------------------------------------------------------------------------- #
SHAPE_CLASSES = ("circle", "square", "triangle")


def _draw_shape(kind: str, size: int, rng: random.Random) -> Image.Image:
    """Draw one shape at 4x resolution, then downscale (gives smooth edges)."""
    S = size * 4
    bg = tuple(rng.randint(200, 255) for _ in range(3))           # light background
    fg = tuple(rng.choice([rng.randint(0, 80), rng.randint(150, 255)]) for _ in range(3))
    if sum(fg) > 600:  # avoid a near-white shape on a light background
        fg = (rng.randint(0, 120), rng.randint(0, 120), rng.randint(0, 255))
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    r = rng.uniform(0.22, 0.38) * S                                # half-size of shape
    cx = rng.uniform(r + S * 0.04, S - r - S * 0.04)
    cy = rng.uniform(r + S * 0.04, S - r - S * 0.04)
    if kind == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg)
    elif kind == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fg)
    elif kind == "triangle":
        d.polygon([(cx, cy - r), (cx - r, cy + r * 0.8), (cx + r, cy + r * 0.8)], fill=fg)
    else:
        raise ValueError(kind)
    return im.resize((size, size), Image.LANCZOS)


def make_synthetic_shapes(out_dir: str | Path, n: int = 600, size: int = 32, seed: int = 0,
                          overwrite: bool = False) -> Path:
    """Create ``n`` images split evenly into ``circle/``, ``square/``, ``triangle/``.

    If the folder already holds the right number of images it is reused (unless
    ``overwrite=True``). Returns the dataset folder.
    """
    out = Path(out_dir)
    existing = _list_images(out) if out.exists() else []
    if existing and len(existing) == n and not overwrite:
        return out
    rng = random.Random(seed)
    for kind in SHAPE_CLASSES:
        (out / kind).mkdir(parents=True, exist_ok=True)
        for old in _list_images(out / kind):
            old.unlink()
    for i in range(n):
        kind = SHAPE_CLASSES[i % len(SHAPE_CLASSES)]
        _draw_shape(kind, size, rng).save(out / kind / f"{kind}_{i:05d}.png")
    return out
