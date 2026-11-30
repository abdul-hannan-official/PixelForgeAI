"""Main Dashboard workspace: brand welcome, live telemetry KPIs, quick launch, recent creations."""
from __future__ import annotations

import shutil

import gradio as gr

from ..config import PATHS
from ..device import get_device_info
from ..models import manager
from .state import AppState
from .theme import (
    SVG_DISK,
    SVG_GPU,
    SVG_IMAGE,
    SVG_LAYERS,
    empty_state,
    esc,
    section_header,
    svg_icon,
)


def render_dashboard_kpis(state: AppState) -> str:
    info = get_device_info()
    used_gb = max(0.0, info.vram_total_gb - info.vram_free_gb) if info.cuda else 0.0
    vram_pct = int(min(100, (used_gb / info.vram_total_gb) * 100)) if info.cuda and info.vram_total_gb > 0 else 0

    models = manager.list_base_models()
    loras = manager.list_loras()
    active = state.generator.model_key or (models[0].key if models else "None")
    active_state = (
        "Loaded in GPU/RAM"
        if state.generator.model_key
        else ("Ready on disk" if models else "Download in Models tab")
    )

    du = shutil.disk_usage(PATHS.root)
    free_gb = du.free / 1024**3
    total_gb = du.total / 1024**3
    disk_pct = int(min(100, ((total_gb - free_gb) / max(total_gb, 0.1)) * 100))

    img_count = state.history.count()
    gpu_val = info.name.replace("NVIDIA GeForce ", "") if info.cuda else "CPU Fallback"
    gpu_sub = (
        f"{info.vram_free_gb:.1f} / {info.vram_total_gb:.1f} GB free · profile {state.generator.profile}"
        if info.cuda
        else "No CUDA GPU detected"
    )

    return f"""
    <div class="pf-kpi-grid">
      <div class="pf-kpi" title="Live NVIDIA CUDA device and free VRAM">
        <div class="pf-kpi-label">{SVG_GPU} GPU &amp; VRAM</div>
        <div class="pf-kpi-value">{esc(gpu_val)}</div>
        <div class="pf-kpi-sub">{esc(gpu_sub)}</div>
        <div class="pf-bar"><div class="pf-bar-fill" style="width:{vram_pct}%"></div></div>
      </div>
      <div class="pf-kpi" title="Primary diffusion pipeline and local adapters">
        <div class="pf-kpi-label">{SVG_LAYERS} Active Model</div>
        <div class="pf-kpi-value">{esc(active)}</div>
        <div class="pf-kpi-sub">{esc(active_state)} · {len(models)} base · {len(loras)} LoRA</div>
      </div>
      <div class="pf-kpi" title="Locally saved PNG renders indexed in SQLite">
        <div class="pf-kpi-label">{SVG_IMAGE} Studio Gallery</div>
        <div class="pf-kpi-value">{img_count} image{"s" if img_count != 1 else ""}</div>
        <div class="pf-kpi-sub">Embedded PNG recipes · SQLite</div>
      </div>
      <div class="pf-kpi" title="Storage volume hosting models, datasets, checkpoints, and outputs">
        <div class="pf-kpi-label">{SVG_DISK} Data Storage</div>
        <div class="pf-kpi-value">{free_gb:.1f} GB free</div>
        <div class="pf-kpi-sub">{esc(PATHS.root)}</div>
        <div class="pf-bar"><div class="pf-bar-fill" style="width:{disk_pct}%"></div></div>
      </div>
    </div>
    """


def recent_gallery_items(state: AppState, limit: int = 8) -> list[tuple[str, str]]:
    items = state.history.list(limit=limit)
    return [(it.path, it.caption) for it in items]


def _recent_empty_html(has_items: bool) -> str:
    if has_items:
        return ""
    return empty_state(
        "history",
        "No creations yet",
        "Your locally generated images will appear here automatically with full embedded prompt & seed metadata.",
        "Tip: Click Fast Draft (LCM 6 steps) on the left to generate your first 512×512 image in ~15 seconds.",
    )


def build_dashboard_tab(state: AppState) -> dict:
    gr.HTML(
        f"""
        <div class="pf-hero">
          <div class="pf-hero-eyebrow">{svg_icon("bolt", 14)} Local AI Creative Studio · Zero Cloud APIs</div>
          <h2>Welcome to PixelForge AI</h2>
          <p>
            Engineered around your 4 GB VRAM GPU for fast local creation. Generate with Stable Diffusion 1.5,
            accelerate drafts 3–4× with LCM-LoRA, paint masked inpainting edits, train a compact diffusion model
            from scratch, or fine-tune custom LoRA adapters completely offline.
          </p>
        </div>
        """
    )

    kpis_html = gr.HTML(render_dashboard_kpis(state), elem_classes=["pf-no-timer"])
    initial_recent = recent_gallery_items(state)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Quick Launch",
                    "Jump straight into a workspace with 4 GB-safe presets",
                    icon="bolt",
                )
            )
            with gr.Row(elem_classes=["pf-action-card"]):
                qa_fast = gr.Button("Fast Draft (6 steps)", variant="primary")
                qa_hq = gr.Button("High Quality 512²", variant="secondary")
            with gr.Row(elem_classes=["pf-action-card"]):
                qa_i2i = gr.Button("Image-to-Image", variant="secondary")
                qa_inpaint = gr.Button("Inpaint Edit", variant="secondary")
            with gr.Row(elem_classes=["pf-action-card"]):
                qa_scratch = gr.Button("Train From Scratch", variant="secondary")
                qa_lora = gr.Button("LoRA Fine-Tuning", variant="secondary")
            with gr.Row(elem_classes=["pf-action-sub"]):
                qa_models = gr.Button("Manage Models", size="sm", variant="secondary")
                refresh_dash_btn = gr.Button("Refresh Dashboard", size="sm", variant="secondary")

        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Recent Creations",
                    "Latest saved PNG outputs from your local gallery",
                    icon="history",
                )
            )
            recent_empty = gr.HTML(
                _recent_empty_html(bool(initial_recent)),
                visible=not bool(initial_recent),
                elem_classes=["pf-no-timer"],
            )
            recent_gal = gr.Gallery(
                value=initial_recent,
                label="Recent Generated Images",
                show_label=False,
                columns=4,
                height=290,
                object_fit="cover",
                visible=bool(initial_recent),
                elem_classes=["pf-canvas-gallery"],
            )

    def _refresh_dashboard():
        items = recent_gallery_items(state)
        has = bool(items)
        return (
            render_dashboard_kpis(state),
            gr.update(value=items, visible=has),
            gr.update(value=_recent_empty_html(has), visible=not has),
        )

    refresh_dash_btn.click(_refresh_dashboard, outputs=[kpis_html, recent_gal, recent_empty])

    return {
        "kpis_html": kpis_html,
        "recent_gal": recent_gal,
        "recent_empty": recent_empty,
        "refresh_fn": _refresh_dashboard,
        "qa_fast": qa_fast,
        "qa_hq": qa_hq,
        "qa_i2i": qa_i2i,
        "qa_inpaint": qa_inpaint,
        "qa_scratch": qa_scratch,
        "qa_lora": qa_lora,
        "qa_models": qa_models,
    }
