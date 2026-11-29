"""Tests for Gradio UI assembly/helpers and LoRA trainer utilities."""
from __future__ import annotations

import numpy as np
from PIL import Image

from pixelforge.training.lora.trainer import LoRAConfig, _discover_pairs
from pixelforge.ui.main import create_app
from pixelforge.ui.tab_generate import _extract_inpaint_pair


def test_extract_inpaint_pair():
    bg = Image.new("RGB", (64, 64), (50, 100, 150))
    # Empty layer -> no mask
    empty_layer = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    im, mask = _extract_inpaint_pair({"background": bg, "layers": [empty_layer]})
    assert im is not None and mask is None

    # Painted stroke -> white mask on black background
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[16:48, 16:48] = [255, 255, 255, 255]
    layer = Image.fromarray(arr, mode="RGBA")
    im2, mask2 = _extract_inpaint_pair({"background": bg, "layers": [layer]})
    assert im2.size == (64, 64)
    assert mask2 is not None and mask2.mode == "L"
    m_arr = np.asarray(mask2)
    assert m_arr[32, 32] == 255
    assert m_arr[0, 0] == 0


def test_gradio_app_builds_cleanly():
    demo, state = create_app()
    assert demo is not None
    assert state.generator is not None
    assert state.history is not None


def test_lora_pair_discovery(tmp_path):
    (tmp_path / "a.png").write_bytes(b"")
    Image.new("RGB", (64, 64), (255, 0, 0)).save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("custom red square caption", encoding="utf-8")
    Image.new("RGB", (64, 64), (0, 255, 0)).save(tmp_path / "b.png")

    pairs = _discover_pairs(tmp_path, fallback_prompt="fallback sks style")
    assert len(pairs) == 2
    assert pairs[0][1] == "custom red square caption"
    assert pairs[1][1] == "fallback sks style"
    cfg = LoRAConfig(run_name="test", data_dir=str(tmp_path))
    assert cfg.resolution == 384 and cfg.rank == 4
