"""Image history: PNG files with embedded metadata + a SQLite index."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, PngImagePlugin

from .config import PATHS

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    path TEXT NOT NULL UNIQUE,
    prompt TEXT,
    negative TEXT,
    mode TEXT,
    model TEXT,
    seed INTEGER,
    width INTEGER,
    height INTEGER,
    steps INTEGER,
    guidance REAL,
    sampler TEXT,
    seconds REAL,
    favorite INTEGER DEFAULT 0,
    params TEXT
);
CREATE INDEX IF NOT EXISTS idx_created ON images(created);
"""


@dataclass
class HistoryItem:
    id: int
    created: float
    path: str
    prompt: str
    negative: str
    mode: str
    model: str
    seed: int
    width: int
    height: int
    steps: int
    guidance: float
    sampler: str
    seconds: float
    favorite: int
    params: dict

    @property
    def caption(self) -> str:
        star = "★ " if self.favorite else ""
        return f"{star}#{self.id} · {self.prompt[:60]}"


def a1111_parameters(p: dict, seed: int) -> str:
    """Human-readable parameter string compatible with common SD tools."""
    s = p.get("prompt", "")
    if p.get("negative_prompt"):
        s += f"\nNegative prompt: {p['negative_prompt']}"
    s += (f"\nSteps: {p.get('steps')}, Sampler: {p.get('sampler')}, CFG scale: "
          f"{p.get('guidance')}, Seed: {seed}, Size: {p.get('width')}x{p.get('height')}, "
          f"Model: {p.get('model')}")
    if p.get("mode") != "txt2img":
        s += f", Denoising strength: {p.get('strength')}"
    return s


class History:
    def __init__(self, db_path: Path | None = None, out_dir: Path | None = None):
        self.out_dir = Path(out_dir or PATHS.outputs)
        self.db_path = Path(db_path or (self.out_dir / "history.db"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        c = sqlite3.connect(self.db_path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def save(self, image: Image.Image, params: dict, seed: int, seconds: float = 0.0) -> HistoryItem:
        """Save the PNG (with metadata) and index it. Never overwrites files."""
        day = self.out_dir / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%H%M%S")
        path = day / f"{stamp}_{seed}.png"
        i = 1
        while path.exists():
            path = day / f"{stamp}_{seed}_{i}.png"
            i += 1
        meta = PngImagePlugin.PngInfo()
        full = {**params, "seed": seed}
        meta.add_text("parameters", a1111_parameters(params, seed))
        meta.add_text("pixelforge", json.dumps(full))
        image.save(path, pnginfo=meta)
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO images (created, path, prompt, negative, mode, model, seed, width,"
                " height, steps, guidance, sampler, seconds, params)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), str(path), params.get("prompt", ""),
                 params.get("negative_prompt", ""), params.get("mode", ""),
                 params.get("model", ""), seed, image.width, image.height,
                 params.get("steps"), params.get("guidance"), params.get("sampler"),
                 seconds, json.dumps(full)))
            new_id = cur.lastrowid
        return self.get(new_id)

    def _row(self, r) -> HistoryItem:
        d = dict(r)
        d["params"] = json.loads(d.get("params") or "{}")
        return HistoryItem(**d)

    def get(self, item_id: int) -> HistoryItem | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM images WHERE id=?", (item_id,)).fetchone()
        return self._row(r) if r else None

    def list(self, search: str = "", favorites_only: bool = False, limit: int = 200) -> list[HistoryItem]:
        q = "SELECT * FROM images WHERE 1=1"
        args: list = []
        if search:
            q += " AND (prompt LIKE ? OR negative LIKE ? OR model LIKE ?)"
            args += [f"%{search}%"] * 3
        if favorites_only:
            q += " AND favorite=1"
        q += " ORDER BY created DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            rows = c.execute(q, args).fetchall()
        items = [self._row(r) for r in rows]
        return [it for it in items if Path(it.path).exists()]

    def toggle_favorite(self, item_id: int) -> bool:
        with self._lock, self._conn() as c:
            c.execute("UPDATE images SET favorite = 1 - favorite WHERE id=?", (item_id,))
            r = c.execute("SELECT favorite FROM images WHERE id=?", (item_id,)).fetchone()
        return bool(r and r[0])

    def delete(self, item_id: int, delete_file: bool = True) -> None:
        """Delete a history entry and (optionally) its PNG inside the outputs folder."""
        it = self.get(item_id)
        if not it:
            return
        p = Path(it.path)
        if delete_file and p.exists() and self.out_dir.resolve() in p.resolve().parents:
            p.unlink()
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM images WHERE id=?", (item_id,))

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM images").fetchone()[0]


def read_png_params(path_or_image) -> dict | None:
    """Recover PixelForge generation parameters from a saved PNG."""
    im = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    raw = im.info.get("pixelforge")
    if raw:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return None
