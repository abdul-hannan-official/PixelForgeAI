"""Hardware Telemetry, Memory Profiles & Studio Settings workspace."""
from __future__ import annotations

import shutil

import gradio as gr
import torch

from ..config import CONFIG_FILE, PATHS, SETTINGS
from ..device import PROFILE_HELP, PROFILES, free_memory, get_device_info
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

    loaded = state.generator.model_key or "None (unloaded)"
    cap = f"sm_{info.capability[0]}{info.capability[1]}" if info.capability else "CPU"
    cuda_str = f"CUDA {info.cuda_runtime}" if info.cuda_runtime else "CPU only"

    return f"""
    <div class="pf-kpi-grid">
      <div class="pf-kpi" title="Detected local compute accelerator">
        <div class="pf-kpi-label">{SVG_GPU} Compute Device</div>
        <div class="pf-kpi-value">{esc(info.name.replace('NVIDIA GeForce ', ''))}</div>
        <div class="pf-kpi-sub">{esc(cap)} · torch {esc(info.torch_version)} · {esc(cuda_str)}</div>
      </div>
      <div class="pf-kpi" title="Available GPU VRAM and current PyTorch tensor allocation">
        <div class="pf-kpi-label">{SVG_SPARK} VRAM Telemetry</div>
        <div class="pf-kpi-value">{info.vram_free_gb:.2f} / {info.vram_total_gb:.2f} GB free</div>
        <div class="pf-kpi-sub">PyTorch allocated: {alloc_mb:.0f} MB</div>
        <div class="pf-bar"><div class="pf-bar-fill" style="width:{vram_pct}%"></div></div>
      </div>
      <div class="pf-kpi" title="Currently resident diffusers pipeline and active memory profile">
        <div class="pf-kpi-label">{SVG_LAYERS} Loaded Pipeline</div>
        <div class="pf-kpi-value">{esc(loaded)}</div>
        <div class="pf-kpi-sub">Active profile: {esc(state.generator.profile)} (req: {esc(SETTINGS.memory_profile)})</div>
      </div>
      <div class="pf-kpi" title="Active PixelForge data storage directory">
        <div class="pf-kpi-label">{SVG_DISK} Data Storage</div>
        <div class="pf-kpi-value">{free_gb:.1f} GB free</div>
        <div class="pf-kpi-sub">{esc(PATHS.root)}</div>
        <div class="pf-bar"><div class="pf-bar-fill" style="width:{disk_pct}%"></div></div>
      </div>
    </div>
    """


def build_settings_tab(state: AppState) -> dict:
    with gr.Column(elem_classes=["pf-panel"]):
        gr.HTML(
            section_header(
                "Hardware & VRAM Telemetry",
                "Live CUDA status and one-click GPU memory release",
                badge="CUDA Local",
                icon="gpu",
                badge_tone="cyan",
            )
        )
        hw_html = gr.HTML(_hardware_cards_html(state), elem_classes=["pf-no-timer"])
        with gr.Row():
            refresh_hw = gr.Button("Refresh Telemetry", variant="secondary")
            unload_btn = gr.Button("Unload Model & Free VRAM", variant="stop")

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Memory Profile",
                    "Control how pipeline components are staged on your 4 GB GPU",
                    icon="lora",
                )
            )
            profile_dd = gr.Dropdown(
                choices=["auto", *PROFILES],
                value=SETTINGS.memory_profile,
                label="Active Memory Profile",
                info="auto selects low_vram on 4 GB cards; balanced fits 512² at 2.72 GB VRAM.",
            )
            profile_guide = "\n".join(f"- **`{k}`** — {v}" for k, v in PROFILE_HELP.items())
            gr.Markdown(profile_guide, elem_classes=["pf-meta-card"])

        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Studio Defaults & Data Directory",
                    f"Persisted locally to {CONFIG_FILE.name}",
                    icon="settings",
                )
            )
            data_dir_in = gr.Textbox(
                value=SETTINGS.data_dir,
                label="Data Directory",
                info="Location for models, outputs, datasets, and checkpoints (restart app after changing).",
            )
            with gr.Row():
                def_w = gr.Slider(256, 768, value=SETTINGS.default_width, step=8, label="Default Width (px)")
                def_h = gr.Slider(256, 768, value=SETTINGS.default_height, step=8, label="Default Height (px)")
            with gr.Row():
                def_steps = gr.Slider(4, 50, value=SETTINGS.default_steps, step=1, label="Default Steps")
                def_cfg = gr.Slider(1.0, 15.0, value=SETTINGS.default_guidance, step=0.5, label="Default CFG Scale")
                def_sampler = gr.Dropdown(choices=SAMPLER_NAMES, value=SETTINGS.default_sampler, label="Default Sampler")

            save_btn = gr.Button("Apply & Save Settings to config.yaml", variant="primary")
            msg_md = gr.Markdown("Settings loaded from active studio configuration.", elem_classes=["pf-status-bar"])

    def _unload():
        state.generator.unload()
        free_memory()
        return _hardware_cards_html(state), "Model unloaded and CUDA cache cleared."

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
        restart_note = " Restart PixelForge for the new data directory to take effect." if SETTINGS.data_dir != prev_dir else ""
        return _hardware_cards_html(state), f"**Saved** to `config.yaml`. Active profile is now **`{active}`**.{restart_note}"

    refresh_hw.click(lambda: _hardware_cards_html(state), outputs=[hw_html])
    unload_btn.click(_unload, outputs=[hw_html, msg_md])
    save_btn.click(
        _save,
        inputs=[profile_dd, def_w, def_h, def_steps, def_cfg, def_sampler, data_dir_in],
        outputs=[hw_html, msg_md],
    )

    return {"hw_html": hw_html}
