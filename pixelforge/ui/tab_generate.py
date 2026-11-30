"""Generate Workspace: Text-to-Image, Image-to-Image, and Inpainting."""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from ..config import PATHS, SETTINGS
from ..engine.generator import Cancelled, GenerationRequest, snap8
from ..engine.schedulers import SAMPLER_NAMES
from ..models import manager
from .state import AppState
from .theme import section_header

ASPECT_PRESETS = {
    "Square 512×512 (recommended)": (512, 512),
    "Compact 384×384 (fastest)": (384, 384),
    "Portrait 512×640": (512, 640),
    "Landscape 640×512": (640, 512),
    "Tall 512×768 (slower)": (512, 768),
    "Wide 768×512 (slower)": (768, 512),
}

STARTER_PROMPTS = [
    ("Cozy Cabin", "a cozy wooden cabin in a snowy pine forest at golden sunset, oil painting, warm light"),
    ("Cyberpunk", "a neon cyberpunk alley in the rain at night, glowing reflections, cinematic lighting"),
    ("Watercolor", "a delicate watercolor illustration of wildflowers and a glass teapot on linen"),
    ("Product", "minimalist ceramic coffee mug on a sunlit oak desk, soft shadows, studio photography"),
]


def _model_choices() -> list[tuple[str, str]]:
    models = manager.list_base_models()
    if not models:
        return [("No models downloaded — open Models tab", "")]
    return [(m.name, m.key) for m in models]


def _lora_choices() -> list[tuple[str, str]]:
    items = [("None", "")]
    for lo in manager.list_loras():
        items.append((f"{lo.name} ({lo.source})", str(lo.path)))
    return items


def _extract_inpaint_pair(editor_val) -> tuple[Image.Image | None, Image.Image | None]:
    """Extract (background RGB, binary white-on-black mask L) from Gradio ImageEditor."""
    if not isinstance(editor_val, dict):
        return None, None
    bg = editor_val.get("background")
    if bg is None:
        return None, None
    bg_img = bg.convert("RGB") if isinstance(bg, Image.Image) else Image.fromarray(bg).convert("RGB")
    layers = editor_val.get("layers") or []
    mask_arr = np.zeros((bg_img.height, bg_img.width), dtype=np.uint8)
    for layer in layers:
        if layer is None:
            continue
        l_img = layer if isinstance(layer, Image.Image) else Image.fromarray(layer)
        l_rgba = l_img.convert("RGBA")
        if l_rgba.size != bg_img.size:
            l_rgba = l_rgba.resize(bg_img.size, Image.NEAREST)
        alpha = np.asarray(l_rgba)[:, :, 3]
        mask_arr = np.maximum(mask_arr, np.where(alpha > 10, 255, 0).astype(np.uint8))
    if mask_arr.max() == 0:
        return bg_img, None
    return bg_img, Image.fromarray(mask_arr, mode="L")


def build_generate_tab(state: AppState) -> dict:
    models = _model_choices()
    default_model = SETTINGS.default_model if any(k == SETTINGS.default_model for _, k in models) else models[0][1]

    with gr.Row(equal_height=False):
        # ---- Left studio controls ----
        with gr.Column(scale=5, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Generate Workspace",
                    "Compose prompts, choose adapters, and tune GTX 1050-safe sampling",
                    badge="Local GPU",
                    icon="generate",
                    badge_tone="cyan",
                )
            )

            mode = gr.Radio(
                choices=[("Text to Image", "txt2img"), ("Image to Image", "img2img"), ("Inpaint", "inpaint")],
                value="txt2img",
                label="Generation Mode",
                info="Switch between pure text synthesis, style transfer, or masked brush editing.",
            )
            prompt = gr.Textbox(
                label="Prompt",
                placeholder="Describe subject, lighting, lens or medium, composition, and mood...",
                lines=3,
            )
            negative = gr.Textbox(
                label="Negative Prompt",
                value="blurry, low quality, distorted, watermark, text",
                info="Terms the sampler actively steers away from.",
                lines=2,
            )
            with gr.Row(elem_classes=["pf-chip"]):
                for label, text in STARTER_PROMPTS:
                    gr.Button(f"+ {label}", size="sm", variant="secondary").click(
                        lambda t=text: t, outputs=[prompt]
                    )

            init_img = gr.Image(
                label="Input Image (Image-to-Image)",
                type="pil",
                visible=False,
                height=250,
            )
            inpaint_editor = gr.ImageEditor(
                label="Inpaint Canvas (upload an image and paint white over the area to replace)",
                type="pil",
                visible=False,
                height=310,
                layers=True,
                brush=gr.Brush(colors=["#ffffff"], default_size=28),
            )
            strength = gr.Slider(
                0.05, 1.0, value=0.65, step=0.05,
                label="Denoising Strength",
                info="0.30 = subtle refinement, 0.65 = balanced restyle, 0.90 = major rewrite.",
                visible=False,
            )

            with gr.Accordion("Model, LoRA & Speed Accelerators", open=True):
                with gr.Row(elem_classes=["pf-align-row"]):
                    model_dd = gr.Dropdown(choices=models, value=default_model, label="Base Model", scale=4)
                    refresh_btn = gr.Button("Refresh", size="sm", variant="secondary", scale=1)
                with gr.Row():
                    lora_dd = gr.Dropdown(choices=_lora_choices(), value="", label="LoRA Adapter", scale=3)
                    lora_weight = gr.Slider(
                        0.0, 1.5, value=0.8, step=0.05,
                        label="LoRA Strength",
                        info="0.6–1.0 typical.",
                        scale=2,
                    )
                with gr.Row():
                    fast_mode = gr.Checkbox(
                        label="Fast Mode (LCM-LoRA, 4–8 steps)",
                        value=False,
                        info="~15 s on GTX 1050 (3–4× faster).",
                    )
                    tiny_vae = gr.Checkbox(
                        label="Tiny VAE (TAESD)",
                        value=False,
                        info="Faster image decode with slightly softer fine detail.",
                    )

            with gr.Accordion("Dimensions & Sampling Parameters", open=True):
                preset_dd = gr.Dropdown(
                    choices=list(ASPECT_PRESETS.keys()),
                    value="Square 512×512 (recommended)",
                    label="Resolution Preset",
                    info="512×512 is the native sweet spot for Stable Diffusion 1.5 on 4 GB VRAM.",
                )
                with gr.Row():
                    width = gr.Slider(256, 768, value=SETTINGS.default_width, step=8, label="Width (px)")
                    height = gr.Slider(256, 768, value=SETTINGS.default_height, step=8, label="Height (px)")
                with gr.Row():
                    steps = gr.Slider(
                        2, 50, value=SETTINGS.default_steps, step=1,
                        label="Steps",
                        info="20–30 for standard samplers; 4–8 for LCM Fast Mode.",
                    )
                    guidance = gr.Slider(
                        1.0, 15.0, value=SETTINGS.default_guidance, step=0.5,
                        label="CFG Scale",
                        info="Higher follows prompt more strictly (6–8 standard; 1.5 LCM).",
                    )
                with gr.Row():
                    sampler = gr.Dropdown(
                        choices=SAMPLER_NAMES,
                        value=SETTINGS.default_sampler if SETTINGS.default_sampler in SAMPLER_NAMES else SAMPLER_NAMES[0],
                        label="Sampler",
                    )
                    batch_size = gr.Slider(
                        1, 4, value=1, step=1,
                        label="Batch Size",
                        info="1–2 recommended on 4 GB VRAM.",
                    )
                with gr.Row(elem_classes=["pf-align-row"]):
                    seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)", scale=3)
                    rand_seed_btn = gr.Button("Random", size="sm", variant="secondary", scale=1)
                    reuse_seed_btn = gr.Button("Last Seed", size="sm", variant="secondary", scale=1)

            with gr.Row():
                gen_btn = gr.Button("Generate Image", variant="primary", scale=3)
                cancel_btn = gr.Button("Cancel", variant="stop", scale=1)

        # ---- Right hero canvas preview ----
        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Studio Canvas",
                    f"Outputs save automatically to {PATHS.outputs} with embedded PNG metadata",
                    icon="history",
                )
            )
            gallery = gr.Gallery(
                label="Generated Output",
                show_label=False,
                columns=2,
                height=580,
                object_fit="contain",
                elem_classes=["pf-canvas-gallery"],
            )
            status_md = gr.Markdown(
                "**Ready.** Enter a prompt or pick a starter chip on the left, then click **Generate Image**.",
                elem_classes=["pf-status-bar"],
            )
            last_seed_state = gr.State(-1)
            last_image_state = gr.State(None)
            with gr.Row():
                send_i2i_btn = gr.Button("Send to Image-to-Image", size="sm", variant="secondary")
                send_inp_btn = gr.Button("Send to Inpaint Canvas", size="sm", variant="secondary")

    # ---- Event wiring (all existing API contracts preserved) ----
    def _on_mode_change(m):
        return (
            gr.update(visible=(m == "img2img")),
            gr.update(visible=(m == "inpaint")),
            gr.update(visible=(m in ("img2img", "inpaint"))),
        )

    mode.change(_on_mode_change, inputs=[mode], outputs=[init_img, inpaint_editor, strength])

    def _on_preset(name):
        w, h = ASPECT_PRESETS.get(name, (512, 512))
        return w, h

    preset_dd.change(_on_preset, inputs=[preset_dd], outputs=[width, height])

    def _on_fast_toggle(enabled):
        if enabled:
            return gr.update(value=6), gr.update(value=1.5)
        return gr.update(value=SETTINGS.default_steps), gr.update(value=SETTINGS.default_guidance)

    fast_mode.change(_on_fast_toggle, inputs=[fast_mode], outputs=[steps, guidance])

    def _refresh_lists():
        mc = _model_choices()
        lc = _lora_choices()
        return gr.update(choices=mc, value=mc[0][1]), gr.update(choices=lc, value="")

    refresh_btn.click(_refresh_lists, outputs=[model_dd, lora_dd])
    rand_seed_btn.click(lambda: -1, outputs=[seed])
    reuse_seed_btn.click(lambda s: s, inputs=[last_seed_state], outputs=[seed])

    def _run_generate(
        m, p_text, neg_text, i2i_im, inp_val, str_val, m_key, lo_path, lo_w,
        fast, t_vae, w, h, st, cfg, samp, bsz, sd, progress=gr.Progress()
    ):
        if not p_text or not p_text.strip():
            raise gr.Error("Please enter a prompt first.")
        if not m_key:
            raise gr.Error("No local model selected. Open the Models tab to download Stable Diffusion 1.5.")
        if state.any_training_running():
            raise gr.Error("Training is currently running on the GPU. Stop training before generating.")

        init_im, mask_im = None, None
        if m == "img2img":
            if i2i_im is None:
                raise gr.Error("Upload an input image for Image-to-Image mode.")
            init_im = i2i_im
        elif m == "inpaint":
            init_im, mask_im = _extract_inpaint_pair(inp_val)
            if init_im is None:
                raise gr.Error("Upload an image in the Inpaint canvas.")
            if mask_im is None:
                raise gr.Error("Paint a mask over the area you want to regenerate.")

        if fast and not manager.is_downloaded("lcm_lora_sd15"):
            raise gr.Error("Fast Mode requires LCM-LoRA (`lcm_lora_sd15`). Download it in the Models tab.")
        if t_vae and not manager.is_downloaded("taesd"):
            raise gr.Error("Tiny VAE requires TAESD (`taesd`). Download it in the Models tab.")

        loras = [(lo_path, float(lo_w))] if lo_path else []
        req = GenerationRequest(
            prompt=p_text.strip(),
            negative_prompt=(neg_text or "").strip(),
            mode=m,
            init_image=init_im,
            mask_image=mask_im,
            strength=float(str_val),
            width=snap8(int(w)),
            height=snap8(int(h)),
            steps=int(st),
            guidance=float(cfg),
            sampler=samp,
            seed=int(sd) if sd is not None else -1,
            batch_size=int(bsz),
            model=m_key,
            loras=loras,
            fast_mode=bool(fast),
            tiny_vae=bool(t_vae),
        )

        progress(0.0, desc="Preparing local pipeline...")

        def on_step(i, total):
            progress(i / max(1, total), desc=f"Denoising step {i}/{total}...")

        try:
            res = state.generator.generate(req, on_step=on_step)
        except Cancelled:
            return gr.update(), "**Cancelled.** Generation stopped cleanly — adjust settings and try again.", gr.update(), gr.update()
        except Exception as e:
            raise gr.Error(str(e))

        saved_paths = []
        pub = req.public_dict()
        for img, s in zip(res.images, res.seeds):
            item = state.history.save(img, pub, seed=s, seconds=res.seconds / len(res.images))
            saved_paths.append((item.path, f"Seed {s}"))

        warn_txt = ("\n\n**Notice:** " + "; ".join(res.warnings)) if res.warnings else ""
        info = (
            f"**Done in {res.seconds:.1f}s** ({res.seconds_per_step:.2f} s/step) · "
            f"Peak VRAM: **{res.peak_vram_gb:.2f} GB** · Profile: `{res.profile}` · "
            f"Seeds: `{', '.join(str(s) for s in res.seeds)}` · "
            f"Saved to `{Path(saved_paths[0][0]).parent}`{warn_txt}"
        )
        return saved_paths, info, res.seeds[0], res.images[0]

    gen_btn.click(
        _run_generate,
        inputs=[
            mode, prompt, negative, init_img, inpaint_editor, strength,
            model_dd, lora_dd, lora_weight, fast_mode, tiny_vae,
            width, height, steps, guidance, sampler, batch_size, seed,
        ],
        outputs=[gallery, status_md, last_seed_state, last_image_state],
    )
    cancel_btn.click(lambda: (state.generator.cancel(), "Cancelling after current denoising step...")[1],
                     outputs=[status_md])

    def _send_to_i2i(img):
        if img is None:
            raise gr.Error("Generate an image first before sending to Image-to-Image.")
        return "img2img", gr.update(value=img, visible=True), gr.update(visible=False), gr.update(visible=True)

    send_i2i_btn.click(
        _send_to_i2i,
        inputs=[last_image_state],
        outputs=[mode, init_img, inpaint_editor, strength],
    )

    def _send_to_inpaint(img):
        if img is None:
            raise gr.Error("Generate an image first before sending to Inpaint.")
        return (
            "inpaint",
            gr.update(visible=False),
            gr.update(value={"background": img, "layers": [], "composite": img}, visible=True),
            gr.update(visible=True),
        )

    send_inp_btn.click(
        _send_to_inpaint,
        inputs=[last_image_state],
        outputs=[mode, init_img, inpaint_editor, strength],
    )

    return {
        "mode": mode,
        "fast_mode": fast_mode,
        "steps": steps,
        "guidance": guidance,
        "init_img": init_img,
        "inpaint_editor": inpaint_editor,
        "strength": strength,
        "model_dd": model_dd,
        "lora_dd": lora_dd,
        "refresh_lists": _refresh_lists,
    }
