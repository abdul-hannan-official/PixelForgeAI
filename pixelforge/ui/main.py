"""Assemble the PixelForge AI desktop studio UI (UI/UX Pro Max MASTER.md)."""
from __future__ import annotations

import gradio as gr

from .. import __version__
from ..config import PATHS, SETTINGS
from ..device import get_device_info
from .state import AppState
from .tab_dashboard import build_dashboard_tab
from .tab_generate import build_generate_tab
from .tab_history import build_history_tab
from .tab_lora import build_lora_tab
from .tab_models import build_models_tab
from .tab_scratch import build_scratch_tab
from .tab_settings import build_settings_tab
from .theme import (
    FORCE_DARK_JS,
    STUDIO_CSS,
    SVG_GPU,
    SVG_LOGO,
    build_studio_theme,
    esc,
)

# Backwards-compatible alias kept for any scripts importing CUSTOM_CSS
CUSTOM_CSS = STUDIO_CSS


def _topbar_html(state: AppState) -> str:
    info = get_device_info()
    gpu_short = info.name.replace("NVIDIA GeForce ", "") if info.cuda else "CPU Mode"
    vram_txt = f"{info.vram_free_gb:.1f}/{info.vram_total_gb:.0f} GB VRAM" if info.cuda else "No CUDA"
    return (
        "<div class='pf-topbar'>"
        "  <div class='pf-brand'>"
        f"    {SVG_LOGO}"
        "    <div>"
        f"      <div class='pf-brand-title'>PixelForge AI <span class='pf-pill pf-pill-violet'>v{esc(__version__)}</span></div>"
        "      <div class='pf-brand-sub'>Local AI Image Generation &amp; Training Studio</div>"
        "    </div>"
        "  </div>"
        "  <div class='pf-topbar-badges'>"
        "    <span class='pf-pill pf-pill-emerald' title='All inference and training run 100% locally'><span class='pf-dot'></span>100% Local</span>"
        f"    <span class='pf-pill pf-pill-cyan' title='Detected CUDA GPU and available VRAM'>{SVG_GPU} {esc(gpu_short)} · {esc(vram_txt)}</span>"
        f"    <span class='pf-pill' title='Active 4 GB VRAM memory strategy'>Profile: {esc(state.generator.profile)}</span>"
        "  </div>"
        "</div>"
    )


def create_app(state: AppState | None = None) -> tuple[gr.Blocks, AppState]:
    state = state or AppState()

    with gr.Blocks(title=f"PixelForge AI Studio v{__version__}") as demo:
        gr.HTML(_topbar_html(state), elem_classes=["pf-no-timer"])

        # Clean studio tab labels — vector SVG icons are injected cleanly via STUDIO_CSS
        with gr.Tabs(selected="dashboard", elem_classes=["pf-main-tabs"]) as tabs:
            with gr.Tab("Dashboard", id="dashboard"):
                dash_refs = build_dashboard_tab(state)
            with gr.Tab("Generate", id="generate"):
                gen_refs = build_generate_tab(state)
            with gr.Tab("History", id="history"):
                hist_refs = build_history_tab(state)
            with gr.Tab("Models", id="models"):
                build_models_tab(state)
            with gr.Tab("Train from Scratch", id="scratch"):
                build_scratch_tab(state)
            with gr.Tab("LoRA Fine-Tuning", id="lora"):
                build_lora_tab(state)
            with gr.Tab("Settings & Hardware", id="settings"):
                build_settings_tab(state)

        # ---- Dashboard quick-launch routing into workspaces ----
        dash_refs["qa_fast"].click(
            lambda: (
                gr.Tabs(selected="generate"),
                "txt2img",
                True,
                6,
                1.5,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
            ),
            outputs=[
                tabs,
                gen_refs["mode"],
                gen_refs["fast_mode"],
                gen_refs["steps"],
                gen_refs["guidance"],
                gen_refs["init_img"],
                gen_refs["inpaint_editor"],
                gen_refs["strength"],
            ],
        )
        dash_refs["qa_hq"].click(
            lambda: (
                gr.Tabs(selected="generate"),
                "txt2img",
                False,
                SETTINGS.default_steps,
                SETTINGS.default_guidance,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
            ),
            outputs=[
                tabs,
                gen_refs["mode"],
                gen_refs["fast_mode"],
                gen_refs["steps"],
                gen_refs["guidance"],
                gen_refs["init_img"],
                gen_refs["inpaint_editor"],
                gen_refs["strength"],
            ],
        )
        dash_refs["qa_i2i"].click(
            lambda: (
                gr.Tabs(selected="generate"),
                "img2img",
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=True),
            ),
            outputs=[tabs, gen_refs["mode"], gen_refs["init_img"], gen_refs["inpaint_editor"], gen_refs["strength"]],
        )
        dash_refs["qa_inpaint"].click(
            lambda: (
                gr.Tabs(selected="generate"),
                "inpaint",
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=True),
            ),
            outputs=[tabs, gen_refs["mode"], gen_refs["init_img"], gen_refs["inpaint_editor"], gen_refs["strength"]],
        )
        dash_refs["qa_scratch"].click(lambda: gr.Tabs(selected="scratch"), outputs=[tabs])
        dash_refs["qa_lora"].click(lambda: gr.Tabs(selected="lora"), outputs=[tabs])
        dash_refs["qa_models"].click(lambda: gr.Tabs(selected="models"), outputs=[tabs])

        # Populate History & Dashboard cleanly on page load
        demo.load(
            lambda: (
                *hist_refs["load"]("", False),
                *dash_refs["refresh_fn"](),
            ),
            outputs=[
                hist_refs["gallery"],
                hist_refs["items_state"],
                hist_refs["details_md"],
                hist_refs["selected_id_state"],
                dash_refs["kpis_html"],
                dash_refs["recent_gal"],
                dash_refs["recent_empty"],
            ],
        )

    return demo, state


def launch_app(host: str = "127.0.0.1", port: int | None = None,
               open_browser: bool | None = None, prevent_thread_lock: bool = False):
    demo, state = create_app()
    return demo.launch(
        server_name=host,
        server_port=port or SETTINGS.server_port,
        inbrowser=SETTINGS.open_browser if open_browser is None else open_browser,
        allowed_paths=[str(PATHS.root)],
        theme=build_studio_theme(),
        css=STUDIO_CSS,
        js=FORCE_DARK_JS,
        prevent_thread_lock=prevent_thread_lock,
    )
