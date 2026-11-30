"""LoRA Fine-Tuning workspace (4 GB VRAM cached-latent SD 1.5 trainer + adapter inventory)."""
from __future__ import annotations

import threading
from pathlib import Path

import gradio as gr

from ..config import PATHS
from ..models import manager
from ..training.lora import LoRAConfig, LoRATrainer
from .state import AppState
from .theme import section_header, status_callout


def _lora_table() -> list[list]:
    loras = manager.list_loras()
    if not loras:
        return [["—", "—", "0.0 MB", f"Exported adapters appear in {PATHS.lora / 'trained'}"]]
    rows = []
    for lo in loras:
        mb = lo.path.stat().st_size / 1024**2 if lo.path.is_file() else 0.0
        rows.append([lo.name, lo.source, f"{mb:.2f} MB", str(lo.path)])
    return rows


def build_lora_tab(state: AppState) -> dict:
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "LoRA Fine-Tuning Studio",
                    "Cached VAE latents & CLIP embeddings + frozen fp16 UNet (~2.15 GB VRAM)",
                    badge="4 GB Optimized",
                    icon="lora",
                    badge_tone="cyan",
                )
            )
            gr.HTML(
                status_callout(
                    "info",
                    "Dataset Format",
                    "Place 5–30 images in a local folder with optional matching .txt caption files. "
                    "Both 384×384 and 512×512 fit inside 4 GB VRAM with gradient checkpointing.",
                )
            )
            run_name = gr.Textbox(
                value="my_style_lora",
                label="LoRA Adapter Name",
                info="Exported as <name>.safetensors into the LoRA folder.",
            )
            data_dir = gr.Textbox(
                value="",
                placeholder=f"e.g. {PATHS.datasets / 'my_style'}",
                label="Training Images Folder",
            )
            prompt = gr.Textbox(
                value="a photo in sks style",
                label="Default Instance Prompt",
                info="Used for any image without a matching .txt sidecar caption.",
            )
            with gr.Row():
                resolution = gr.Radio(
                    choices=[384, 512],
                    value=384,
                    label="Resolution (px)",
                    info="384px faster; 512px verified at 2.15 GB VRAM.",
                )
                rank = gr.Slider(
                    4, 16, value=4, step=4,
                    label="LoRA Rank",
                    info="Rank 4 = ~0.8M params (~3 MB file); 8–16 for richer detail.",
                )
            with gr.Row():
                steps = gr.Number(value=150, precision=0, label="Optimizer Steps")
                lr = gr.Number(value=1e-4, label="Learning Rate")
            grad_accum = gr.Slider(
                1, 8, value=4, step=1,
                label="Gradient Accumulation (effective batch size)",
                info="Accumulates micro-steps without increasing peak VRAM.",
            )
            with gr.Row():
                start_btn = gr.Button("Start LoRA Training", variant="primary", scale=2)
                stop_btn = gr.Button("Stop & Export", variant="stop", scale=1)
                poll_btn = gr.Button("Refresh", variant="secondary", scale=1)

        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Training Monitor & Loss",
                    "Live step progress, min-SNR loss curve, and VRAM log",
                    icon="activity",
                )
            )
            status_md = gr.Markdown(
                "**Idle.** Select a training dataset folder on the left and click **Start LoRA Training**.",
                elem_classes=["pf-status-bar"],
            )
            loss_img = gr.Image(label="LoRA Loss Curve", interactive=False, height=260)
            logs_box = gr.Textbox(
                label="LoRA Training Log",
                placeholder="Precomputation status, step loss, and peak VRAM appear here during training...",
                lines=8,
                interactive=False,
            )

    with gr.Column(elem_classes=["pf-panel"]):
        gr.HTML(
            section_header(
                "LoRA Adapters & Checkpoints",
                f"Adapters stored in {PATHS.lora} — immediately selectable in the Generate tab",
                icon="checkpoint",
            )
        )
        lora_df = gr.Dataframe(
            headers=["Name", "Source", "Size", "File Path"],
            value=_lora_table(),
            interactive=False,
        )
        refresh_loras_btn = gr.Button("Refresh LoRA Checkpoints", size="sm", variant="secondary")

    def _start(r_name, d_dir, inst_p, res, rnk, st, ga, lr_val):
        job = state.lora_job
        if state.any_training_running():
            raise gr.Error("Another training job is already running. Stop it before starting a new one.")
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
            st_txt = f"**Error:** {job.error} — check dataset folder and available VRAM, then retry."
        elif job.running:
            pct = int(100 * job.last_step / max(1, job.total_steps))
            st_txt = (
                f"**Running** (`{job.phase}`) · Step **{job.last_step} / {job.total_steps}** ({pct}%) · "
                f"Loss: `{job.last_loss:.4f}`"
            )
        elif job.phase in ("done", "stopped"):
            st_txt = (
                f"**{job.phase.capitalize()}** at step **{job.last_step} / {job.total_steps}** · "
                f"Exported LoRA: `{job.checkpoint_path}`  \n"
                "Click **Refresh** in the **Generate** tab to apply your trained LoRA."
            )
        else:
            st_txt = "**Idle.**"
        l_img = job.loss_plot_path if job.loss_plot_path and Path(job.loss_plot_path).is_file() else None
        return st_txt, l_img, "\n".join(job.logs[-40:])

    start_btn.click(
        _start,
        inputs=[run_name, data_dir, prompt, resolution, rank, steps, grad_accum, lr],
        outputs=[status_md, loss_img, logs_box],
    )
    stop_btn.click(_stop, outputs=[status_md, loss_img, logs_box])
    poll_btn.click(_poll, outputs=[status_md, loss_img, logs_box])
    refresh_loras_btn.click(lambda: _lora_table(), outputs=[lora_df])

    return {"lora_df": lora_df}
