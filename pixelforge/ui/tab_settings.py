"""Hardware Telemetry, Memory Profiles & Studio Settings workspace."""
from __future__ import annotations

import shutil

import gradio as gr
import torch

from ..config import CONFIG_FILE, PATHS, SETTINGS
from ..device import PROFILES, free_memory, get_device_info
from ..engine.schedulers import SAMPLER_NAMES
from .state import AppState
from .theme import SVG_DISK, SVG_GPU, SVG_LAYERS, SVG_SPARK, esc, section_header


def _hardware_cards_html(state: AppState) -> str:
    info = get_device_info()
    alloc_mb = (torch.cuda.memory_allocated() / 1024**2) if info.cuda else 0.0
    used_gb = max(0.0, info.vram_total_gb - info.vram_free_gb) if info.cuda else 0.0
    vram_pct = int(min(100, (used_gb / info.vram_total_gb) * 100)) if info.cuda and info.vram_total_gb > 0 else 0

    du = shutil.disk_usage(PATHS.root)
    free_gb = du.free / 1024**3
    total_gb = du.total / 1024**3
    disk_pct = int(min(100, ((total_gb - free_gb) / max(total_gb, 0.1)) * 100))

    loaded = state.generator.model_key or "Unloaded"
    cap = f"sm_{info.capability[0]}{info.capability[1]}" if info.capability else "CPU"
    cuda_str = f"CUDA {info.cuda_runtime}" if info.cuda_runtime else "CPU"

    return f"""
    <div class="pf-kpi-grid">
      <div class="pf-kpi">
        <div class="pf-kpi-ic">{SVG_GPU}</div>
        <div class="pf-kpi-value">{esc(info.name.replace('NVIDIA GeForce ', ''))}</div>
        <div class="pf-kpi-label">Device</div>
        <div class="pf-kpi-sub">{esc(cap)} · torch {esc(info.torch_version.split('+')[0])}</div>
      </div>
      <div class="pf-kpi">
        <div class="pf-kpi-ic">{SVG_SPARK}</div>
        <div class="pf-kpi-value">{info.vram_free_gb:.2f}/{info.vram_total_gb:.2f} GB</div>
        <div class="pf-kpi-label">Free VRAM</div>
        <div class="pf-kpi-sub">PyTorch: {alloc_mb:.0f} MB</div>
        <div class="pf-bar"><div class="pf-bar-fill" style="width:{vram_pct}%"></div></div>
      </div>
      <div class="pf-kpi">
        <div class="pf-kpi-ic">{SVG_LAYERS}</div>
        <div class="pf-kpi-value">{esc(loaded)}</div>
        <div class="pf-kpi-label">Active Pipeline</div>
        <div class="pf-kpi-sub">{esc(state.generator.profile)} · req: {esc(SETTINGS.memory_profile)}</div>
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


def build_settings_tab(state: AppState) -> dict:
    with gr.Column(elem_classes=["pf-panel"]):
        gr.HTML(
            section_header(
                "Hardware & VRAM",
                subtitle="Live CUDA telemetry, pipeline memory state & instant VRAM release",
                badge="CUDA",
                icon="gpu",
                badge_tone="blue",
            )
        )
        hw_html = gr.HTML(_hardware_cards_html(state), elem_classes=["pf-no-timer"])
        with gr.Row():
            refresh_hw = gr.Button("Refresh Telemetry", variant="secondary")
            unload_btn = gr.Button("Unload VRAM", variant="stop")

    with gr.Row(equal_height=False):
        with gr.Column(scale=4, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Memory Profile",
                    subtitle="Select GPU offloading strategy for 4 GB+ GPUs",
                    icon="lora",
                    badge_tone="blue",
                )
            )
            profile_dd = gr.Dropdown(
                choices=["auto", *PROFILES],
                value=SETTINGS.memory_profile,
                label="Profile",
            )

        with gr.Column(scale=8, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Studio Defaults",
                    subtitle="Persistent generation dimensions, sampler & local data directory",
                    badge=CONFIG_FILE.name,
                    icon="settings",
                    badge_tone="blue",
                )
            )
            data_dir_in = gr.Textbox(value=SETTINGS.data_dir, label="Data Directory")
            with gr.Row():
                def_w = gr.Slider(256, 768, value=SETTINGS.default_width, step=8, label="Width")
                def_h = gr.Slider(256, 768, value=SETTINGS.default_height, step=8, label="Height")
            with gr.Row():
                def_steps = gr.Slider(4, 50, value=SETTINGS.default_steps, step=1, label="Steps")
                def_cfg = gr.Slider(1.0, 15.0, value=SETTINGS.default_guidance, step=0.5, label="CFG")
                def_sampler = gr.Dropdown(choices=SAMPLER_NAMES, value=SETTINGS.default_sampler, label="Sampler")

            save_btn = gr.Button("Save Settings", variant="primary")
            msg_md = gr.Markdown("Ready", elem_classes=["pf-status-bar"])

    def _unload():
        state.generator.unload()
        free_memory()
        return _hardware_cards_html(state), "VRAM cleared."

    def _save(prof, w, h, st, cfg, samp, d_dir):
        prev_dir = SETTINGS.data_dir
        SETTINGS.memory_profile = prof
        SETTINGS.default_width = int(w)
        SETTINGS.default_height = int(h)
        SETTINGS.default_steps = int(st)
        SETTINGS.default_guidance = float(cfg)
        SETTINGS.default_sampler = samp
        if d_dir and d_dir.strip():
            SETTINGS.data_dir = d_dir.strip()
        SETTINGS.save()
        active = state.generator.set_profile(prof)
        note = " Restart for new data directory." if SETTINGS.data_dir != prev_dir else ""
        return _hardware_cards_html(state), f"Saved · profile `{active}`.{note}"

    refresh_hw.click(lambda: _hardware_cards_html(state), outputs=[hw_html])
    unload_btn.click(_unload, outputs=[hw_html, msg_md])
    save_btn.click(
        _save,
        inputs=[profile_dd, def_w, def_h, def_steps, def_cfg, def_sampler, data_dir_in],
        outputs=[hw_html, msg_md],
    )

    return {"hw_html": hw_html}
