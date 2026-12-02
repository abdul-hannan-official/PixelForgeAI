"""Dashboard workspace: UI UX Pro Max hero, capability strip, 4 glass stat cards, 2-col Quick Launch & 4x2 Recent Creations."""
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
)


def render_dashboard_kpis(state: AppState) -> str:
    info = get_device_info()
    used_gb = max(0.0, info.vram_total_gb - info.vram_free_gb) if info.cuda else 0.0
    vram_pct = int(min(100, (used_gb / info.vram_total_gb) * 100)) if info.cuda and info.vram_total_gb > 0 else 0

    models = manager.list_base_models()
    loras = manager.list_loras()
    active = state.generator.model_key or (models[0].key if models else "None")
    active_state = "Loaded" if state.generator.model_key else ("Ready" if models else "Missing")

    du = shutil.disk_usage(PATHS.root)
    free_gb = du.free / 1024**3
    total_gb = du.total / 1024**3
    disk_pct = int(min(100, ((total_gb - free_gb) / max(total_gb, 0.1)) * 100))

    img_count = state.history.count()
    gpu_val = info.name.replace("NVIDIA GeForce ", "") if info.cuda else "CPU"
    gpu_sub = f"{info.vram_free_gb:.1f}/{info.vram_total_gb:.0f} GB · {state.generator.profile}" if info.cuda else "No CUDA"

    return f"""
    <div class="pf-kpi-grid">
      <div class="pf-kpi">
        <div class="pf-kpi-ic">{SVG_GPU}</div>
        <div class="pf-kpi-value">{esc(gpu_val)}</div>
        <div class="pf-kpi-label">GPU Compute</div>
        <div class="pf-kpi-sub">{esc(gpu_sub)}</div>
        <div class="pf-bar"><div class="pf-bar-fill" style="width:{vram_pct}%"></div></div>
      </div>
      <div class="pf-kpi">
        <div class="pf-kpi-ic">{SVG_LAYERS}</div>
        <div class="pf-kpi-value">{esc(active)}</div>
        <div class="pf-kpi-label">Active Model</div>
        <div class="pf-kpi-sub">{esc(active_state)} · {len(models)} base · {len(loras)} LoRA</div>
      </div>
      <div class="pf-kpi">
        <div class="pf-kpi-ic">{SVG_IMAGE}</div>
        <div class="pf-kpi-value">{img_count}</div>
        <div class="pf-kpi-label">Saved PNGs</div>
        <div class="pf-kpi-sub">PNG + JSON recipes</div>
      </div>
      <div class="pf-kpi">
        <div class="pf-kpi-ic">{SVG_DISK}</div>
        <div class="pf-kpi-value">{free_gb:.1f} GB</div>
        <div class="pf-kpi-label">Free Storage</div>
        <div class="pf-kpi-sub">{esc(PATHS.root)}</div>
        <div class="pf-bar"><div class="pf-bar-fill" style="width:{disk_pct}%"></div></div>
      </div>
    </div>
    """


def _hero_html() -> str:
    pills = [
        ("#10B981", "100% Offline"),
        ("#3B82F6", "Stable Diffusion 1.5"),
        ("#F97316", "LCM-LoRA 3.5×"),
        ("#06B6D4", "TAESD Fast Decode"),
        ("#8B5CF6", "Scratch DDPM"),
        ("#6366F1", "4 GB LoRA Trainer"),
    ]
    pill_html = "".join(
        f"<span class='pf-cap-pill'><span class='pf-cap-dot' style='background:{c}'></span>{esc(lbl)}</span>"
        for c, lbl in pills
    )
    return (
        f"<div class='pf-cap-strip'>{pill_html}</div>"
        "<div class='pf-studio-hero'>"
        "  <div class='pf-hero-wordmark'>PixelForge AI</div>"
        "  <div class='pf-hero-heading'>Local Creative Studio</div>"
        "  <p class='pf-hero-sub'>Generate 512×512 artwork, paint masked edits, train scratch diffusion models, and fine-tune LoRA adapters offline on 4 GB VRAM.</p>"
        "</div>"
    )


def recent_gallery_items(state: AppState, limit: int = 8) -> list[tuple[str, str]]:
    items = state.history.list(limit=limit)
    return [(it.path, f"#{it.id}") for it in items]


def _recent_empty_html(has_items: bool) -> str:
    if has_items:
        return ""
    return empty_state("history", "No creations yet", "Generate your first local image with Fast Draft.", "6 steps · ~14s")


def build_dashboard_tab(state: AppState) -> dict:
    gr.HTML(_hero_html(), elem_classes=["pf-no-timer"])
    kpis_html = gr.HTML(render_dashboard_kpis(state), elem_classes=["pf-no-timer"])
    initial_recent = recent_gallery_items(state)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["pf-panel"]):
            gr.HTML(section_header("Quick Launch", "Start a workflow with 4 GB-safe presets", icon="bolt"))
            with gr.Row(elem_classes=["pf-action-hero"]):
                qa_fast = gr.Button("Fast Draft", variant="primary", min_width=0)
                qa_hq = gr.Button("High Quality", variant="secondary", min_width=0)
            with gr.Row(elem_classes=["pf-action-card"]):
                qa_i2i = gr.Button("Image-to-Image", variant="secondary", min_width=0)
                qa_inpaint = gr.Button("Inpaint", variant="secondary", min_width=0)
            with gr.Row(elem_classes=["pf-action-card"]):
                qa_scratch = gr.Button("Scratch DDPM", variant="secondary", min_width=0)
                qa_lora = gr.Button("LoRA Train", variant="secondary", min_width=0)
            with gr.Row(elem_classes=["pf-action-card"]):
                qa_models = gr.Button("Models", variant="secondary", min_width=0)
                refresh_dash_btn = gr.Button("Refresh", variant="secondary", min_width=0)

        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gr.HTML(section_header("Recent Creations", "Latest locally rendered PNG outputs", icon="history"))
            recent_empty = gr.HTML(
                _recent_empty_html(bool(initial_recent)),
                visible=not bool(initial_recent),
                elem_classes=["pf-no-timer"],
            )
            recent_gal = gr.Gallery(
                value=initial_recent,
                label="Recent Creations",
                show_label=False,
                columns=4,
                height=340,
                object_fit="cover",
                visible=bool(initial_recent),
                elem_classes=["pf-canvas-gallery", "pf-recent-gallery"],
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
