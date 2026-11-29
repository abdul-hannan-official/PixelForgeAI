"""LoRA Fine-Tuning tab (4 GB VRAM cached-latent SD 1.5 LoRA trainer)."""
from __future__ import annotations

import threading
from pathlib import Path

import gradio as gr

from ..models import manager
from ..training.lora import LoRAConfig, LoRATrainer
from .state import AppState


def build_lora_tab(state: AppState) -> dict:
    gr.Markdown(
        "### LoRA Fine-Tuning for Stable Diffusion 1.5 (4 GB VRAM Optimized)\n"
        "Precomputes VAE latents and CLIP text embeddings, unloads both encoders, and trains only "
        "lightweight LoRA adapters on the frozen fp16 UNet with gradient checkpointing.  \n"
        "- **384×384** is reliable on the GTX 1050 (4 GB); **512×512** is experimental.  \n"
        "- Put 5–30 images in a folder (optional matching `.txt` caption files; otherwise the Instance Prompt is used).  \n"
        "- Exported `.safetensors` adapters appear automatically in the **Generate** tab's LoRA dropdown."
    )

    with gr.Row():
        with gr.Column(scale=5):
            run_name = gr.Textbox(value="my_style_lora", label="LoRA Name (output filename)")
            data_dir = gr.Textbox(value="", placeholder="e.g. D:\\PixelForgeData\\datasets\\my_style", label="Training Images Folder")
            prompt = gr.Textbox(value="a photo in sks style", label="Default Instance Prompt (when no .txt caption file)")
            with gr.Row():
                resolution = gr.Radio(choices=[384, 512], value=384, label="Resolution (384 recommended / 512 experimental)")
                rank = gr.Slider(4, 16, value=4, step=4, label="LoRA Rank (4 = lightest)")
            with gr.Row():
                steps = gr.Number(value=150, precision=0, label="Optimizer Steps")
                grad_accum = gr.Slider(1, 8, value=4, step=1, label="Gradient Accumulation")
                lr = gr.Number(value=1e-4, label="Learning Rate")
            with gr.Row():
                start_btn = gr.Button("▶ Start LoRA Training", variant="primary")
                stop_btn = gr.Button("⏹ Stop & Export LoRA", variant="stop")
                poll_btn = gr.Button("↻ Refresh Progress")

        with gr.Column(scale=5):
            status_md = gr.Markdown("Idle.")
            loss_img = gr.Image(label="LoRA Training Loss", interactive=False, height=260)
            logs_box = gr.Textbox(label="LoRA Training Log", lines=9, interactive=False)

    def _start(r_name, d_dir, inst_p, res, rnk, st, ga, lr_val):
        job = state.lora_job
        if state.any_training_running():
            raise gr.Error("Another training job is already running.")
        if not d_dir or not Path(d_dir.strip()).is_dir():
            raise gr.Error("Enter an existing folder containing training images.")
        if not manager.is_downloaded("sd15"):
            raise gr.Error("Download Stable Diffusion 1.5 (`sd15`) in the Models tab first.")

        state.ensure_gpu_free_for_training()
        cfg = LoRAConfig(
            run_name=(r_name or "custom_lora").strip(),
            data_dir=d_dir.strip(),
            instance_prompt=(inst_p or "a photo in sks style").strip(),
            resolution=int(res),
            rank=int(rnk),
            alpha=int(rnk),
            steps=max(10, int(st)),
            grad_accum=int(ga),
            lr=float(lr_val),
        )
        job.logs.clear()
        job.error = None
        job.phase = "starting"
        job.last_step = 0
        job.total_steps = cfg.steps
        job.checkpoint_path = None

        def on_progress(step, total, loss, info):
            job.last_step = step
            job.total_steps = total
            job.last_loss = loss
            job.phase = info.get("phase", "train")
            if info.get("loss_plot_path") or info.get("loss_plot"):
                job.loss_plot_path = info.get("loss_plot_path") or info.get("loss_plot")
            if info.get("lora_path") or info.get("checkpoint_path"):
                job.checkpoint_path = info.get("lora_path") or info.get("checkpoint_path")

        trainer = LoRATrainer(cfg, progress_callback=on_progress, log_fn=job.append_log)
        job.trainer = trainer

        def worker():
            try:
                trainer.train()
            except Exception as exc:
                job.error = str(exc)
                job.phase = "error"
                job.append_log(f"ERROR: {exc}")

        t = threading.Thread(target=worker, daemon=True)
        job.thread = t
        t.start()
        return _poll()

    def _stop():
        job = state.lora_job
        if job.trainer is not None and job.running:
            job.trainer.request_stop()
            job.append_log("Stop requested — exporting current LoRA after this step...")
        return _poll()

    def _poll():
        job = state.lora_job
        if job.error:
            st_txt = f"❌ **Error:** {job.error}"
        elif job.running:
            st_txt = (f"🏃 **Running** (`{job.phase}`) · Step **{job.last_step} / {job.total_steps}** · "
                      f"Loss: `{job.last_loss:.4f}`")
        elif job.phase in ("done", "stopped"):
            st_txt = (f"✅ **{job.phase.capitalize()}** at step **{job.last_step} / {job.total_steps}** · "
                      f"Exported LoRA: `{job.checkpoint_path}`  \n"
                      "Click **↻ Refresh** in the **Generate** tab to use your new LoRA!")
        else:
            st_txt = "Idle."
        l_img = job.loss_plot_path if job.loss_plot_path and Path(job.loss_plot_path).is_file() else None
        return st_txt, l_img, "\n".join(job.logs[-40:])

    start_btn.click(
        _start,
        inputs=[run_name, data_dir, prompt, resolution, rank, steps, grad_accum, lr],
        outputs=[status_md, loss_img, logs_box],
    )
    stop_btn.click(_stop, outputs=[status_md, loss_img, logs_box])
    poll_btn.click(_poll, outputs=[status_md, loss_img, logs_box])

    return {}
