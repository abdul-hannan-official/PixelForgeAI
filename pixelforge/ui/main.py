"""Assemble the PixelForge AI multi-tab Gradio 6 application."""
from __future__ import annotations

import gradio as gr

from .. import __version__
from ..config import PATHS, SETTINGS
from ..device import get_device_info
from .state import AppState
from .tab_generate import build_generate_tab
from .tab_history import build_history_tab
from .tab_lora import build_lora_tab
from .tab_models import build_models_tab
from .tab_scratch import build_scratch_tab
from .tab_settings import build_settings_tab

CUSTOM_CSS = """
.pf-header {
    padding: 12px 18px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(79,70,229,0.14), rgba(14,165,233,0.08));
    border: 1px solid rgba(99,102,241,0.28);
    margin-bottom: 10px;
}
.pf-header h1 { margin: 0 0 4px 0; font-size: 1.45rem; }
.pf-header p { margin: 0; opacity: 0.85; font-size: 0.9rem; }
"""


def create_app(state: AppState | None = None) -> tuple[gr.Blocks, AppState]:
    state = state or AppState()
    info = get_device_info()

    with gr.Blocks(title=f"PixelForge AI v{__version__}") as demo:
        gr.HTML(
            f"<div class='pf-header'>"
            f"<h1>⚡ PixelForge AI <span style='font-size:0.75em;opacity:0.7'>v{__version__}</span></h1>"
            f"<p>100% Local AI Image Studio · Hardware: <b>{info.summary}</b> · "
            f"Profile: <code>{state.generator.profile}</code> · Data: <code>{PATHS.root}</code></p>"
            f"</div>"
        )

        with gr.Tabs():
            with gr.Tab("✨ Generate"):
                build_generate_tab(state)
            with gr.Tab("🖼 History"):
                hist_refs = build_history_tab(state)
            with gr.Tab("📦 Models"):
                build_models_tab(state)
            with gr.Tab("🧪 Train from Scratch"):
                build_scratch_tab(state)
            with gr.Tab("🎛 LoRA Fine-Tuning"):
                build_lora_tab(state)
            with gr.Tab("⚙ Settings & Hardware"):
                build_settings_tab(state)

        # Populate History gallery automatically when the page loads
        demo.load(
            lambda: hist_refs["load"]("", False),
            outputs=[
                hist_refs["gallery"],
                hist_refs["items_state"],
                hist_refs["details_md"],
                hist_refs["selected_id_state"],
            ],
        )

    return demo, state


def launch_app(host: str = "127.0.0.1", port: int | None = None,
               open_browser: bool | None = None, prevent_thread_lock: bool = False):
    demo, state = create_app()
    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
    return demo.launch(
        server_name=host,
        server_port=port or SETTINGS.server_port,
        inbrowser=SETTINGS.open_browser if open_browser is None else open_browser,
        allowed_paths=[str(PATHS.root)],
        theme=theme,
        css=CUSTOM_CSS,
        prevent_thread_lock=prevent_thread_lock,
    )
