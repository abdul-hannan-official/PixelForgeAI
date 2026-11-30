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
    from pathlib import Path
    from pixelforge.ui.tab_dashboard import render_dashboard_kpis
    from pixelforge.ui.tab_lora import _lora_table
    from pixelforge.ui.tab_models import _catalog_cards_html
    from pixelforge.ui.tab_scratch import _runs_table
    from pixelforge.ui.tab_settings import _hardware_cards_html
    from pixelforge.ui.theme import (
        STUDIO_CSS,
        build_studio_theme,
        empty_state,
        status_callout,
        svg_icon,
    )

    theme = build_studio_theme()
    assert theme is not None and "pf-topbar" in STUDIO_CSS
    assert "prefers-reduced-motion" in STUDIO_CSS
    assert "aria-hidden=\"true\"" in svg_icon("gpu")
    assert "pf-empty" in empty_state("history", "Empty", "No items yet")
    assert "role='alert'" in status_callout("error", "Error", "Fix path")

    # Enforce UI/UX Pro Max rule: zero structural emojis in pixelforge/ui/*.py
    ui_dir = Path(__file__).resolve().parent.parent / "pixelforge" / "ui"
    for py_file in ui_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert not any(ord(ch) > 0x1F000 for ch in text), f"Emoji found in {py_file.name}"

    demo, state = create_app()
    assert demo is not None
    assert state.generator is not None
    assert state.history is not None
    assert "pf-kpi-grid" in render_dashboard_kpis(state)
    assert "pf-model-grid" in _catalog_cards_html()
    assert "pf-kpi-grid" in _hardware_cards_html(state)
    assert isinstance(_runs_table(), list) and len(_runs_table()) >= 1
    assert isinstance(_lora_table(), list) and len(_lora_table()) >= 1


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
