"""Hardware & Settings tab."""
from __future__ import annotations

import shutil

import gradio as gr

from ..config import PATHS, SETTINGS
from ..device import PROFILE_HELP, PROFILES, free_memory, get_device_info
from ..engine.schedulers import SAMPLER_NAMES
from .state import AppState


def _hardware_markdown(state: AppState) -> str:
    info = get_device_info()
    c_free = shutil.disk_usage(Path_root := PATHS.root).free / 1024**3
    loaded = state.generator.model_key or "None (unloaded)"
    return (
        f"### System & GPU Status\n"
        f"- **Device:** `{info.summary}`\n"
        f"- **Active memory profile:** `{state.generator.profile}` (requested: `{SETTINGS.memory_profile}`)\n"
        f"- **Currently loaded model:** `{loaded}`\n"
        f"- **Data directory:** `{Path_root}` (**{c_free:.1f} GB** free)\n"
        f"- **Saved images indexed:** {state.history.count()}"
    )


def build_settings_tab(state: AppState) -> dict:
    hw_md = gr.Markdown(_hardware_markdown(state))
    with gr.Row():
        refresh_hw = gr.Button("↻ Refresh Hardware Status")
        unload_btn = gr.Button("🧹 Unload Model & Free VRAM", variant="secondary")

    gr.Markdown("---\n### Memory Profile & Defaults")
    profile_help_md = "\n".join(f"- **`{k}`**: {v}" for k, v in PROFILE_HELP.items())
    gr.Markdown(profile_help_md)

    profile_dd = gr.Dropdown(
        choices=["auto", *PROFILES],
        value=SETTINGS.memory_profile,
        label="Memory Profile (auto selects low_vram on 4 GB GTX 1050)",
    )
    with gr.Row():
        def_w = gr.Slider(256, 768, value=SETTINGS.default_width, step=8, label="Default Width")
        def_h = gr.Slider(256, 768, value=SETTINGS.default_height, step=8, label="Default Height")
    with gr.Row():
        def_steps = gr.Slider(4, 50, value=SETTINGS.default_steps, step=1, label="Default Steps")
        def_cfg = gr.Slider(1.0, 15.0, value=SETTINGS.default_guidance, step=0.5, label="Default CFG")
        def_sampler = gr.Dropdown(choices=SAMPLER_NAMES, value=SETTINGS.default_sampler, label="Default Sampler")

    save_btn = gr.Button("💾 Apply & Save Settings to config.yaml", variant="primary")
    msg_md = gr.Markdown("")

    def _unload():
        state.generator.unload()
        free_memory()
        return _hardware_markdown(state), "Model unloaded and CUDA cache cleared."

    def _save(prof, w, h, st, cfg, samp):
        SETTINGS.memory_profile = prof
        SETTINGS.default_width = int(w)
        SETTINGS.default_height = int(h)
        SETTINGS.default_steps = int(st)
        SETTINGS.default_guidance = float(cfg)
        SETTINGS.default_sampler = samp
        SETTINGS.save()
        active = state.generator.set_profile(prof)
        return _hardware_markdown(state), f"✅ Saved to `config.yaml`. Active profile is now **`{active}`**."

    refresh_hw.click(lambda: _hardware_markdown(state), outputs=[hw_md])
    unload_btn.click(_unload, outputs=[hw_md, msg_md])
    save_btn.click(_save, inputs=[profile_dd, def_w, def_h, def_steps, def_cfg, def_sampler],
                   outputs=[hw_md, msg_md])

    return {"hw_md": hw_md}
