"""LoRA Fine-Tuning workspace (4 GB VRAM cached-latent SD 1.5 trainer + adapter inventory)."""
from __future__ import annotations

import threading
from pathlib import Path

import gradio as gr

from ..config import PATHS
from ..models import manager
from ..training.lora import LoRAConfig, LoRATrainer
from .state import AppState
from .theme import section_header


def _lora_table() -> list[list]:
    loras = manager.list_loras()
    if not loras:
        return [["—", "—", "0.0 MB", "None"]]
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
                    "LoRA Studio",
                    subtitle="4 GB VRAM cached-latent SD 1.5 style & concept adapter trainer",
                    badge="4 GB Safe",
                    icon="lora",
                    badge_tone="blue",
                )
            )
            run_name = gr.Textbox(value="my_style_lora", label="Adapter Name")
            data_dir = gr.Textbox(
                value="",
                placeholder=str(PATHS.datasets / "my_style"),
                label="Images Folder",
            )
            prompt = gr.Textbox(value="a photo in sks style", label="Instance Prompt")
            with gr.Row():
                resolution = gr.Radio(choices=[384, 512], value=384, label="Resolution")
                rank = gr.Slider(4, 16, value=4, step=4, label="Rank")
            with gr.Row():
                steps = gr.Number(value=150, precision=0, label="Steps")
                lr = gr.Number(value=1e-4, label="LR")
            grad_accum = gr.Slider(1, 8, value=4, step=1, label="Grad Accum")
            with gr.Row():
                start_btn = gr.Button("Start", variant="primary", scale=2)
                stop_btn = gr.Button("Stop & Export", variant="stop", scale=1)
                poll_btn = gr.Button("Refresh", variant="secondary", scale=1)

        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Training Monitor",
                    subtitle="Live loss curve, progress step count & training console",
                    icon="activity",
                    badge_tone="blue",
                )
            )
            status_md = gr.Markdown("Idle", elem_classes=["pf-status-bar"])
            loss_img = gr.Image(label="Loss Curve", interactive=False, height=250)
            logs_box = gr.Textbox(label="Log", lines=7, interactive=False)

    with gr.Column(elem_classes=["pf-panel"]):
        gr.HTML(
            section_header(
                "Trained & Imported Adapters",
                subtitle="Local .safetensors LoRA inventory ready for the Generate workspace",
                icon="checkpoint",
                badge_tone="blue",
            )
        )
        lora_df = gr.Dataframe(
            headers=["Name", "Source", "Size", "Path"],
            value=_lora_table(),
            interactive=False,
        )
        refresh_loras_btn = gr.Button("Refresh", size="sm", variant="secondary")

    def _start(r_name, d_dir, inst_p, res, rnk, st, ga, lr_val):
        job = state.lora_job
        if state.any_training_running():
            raise gr.Error("Stop active training first.")
        if not d_dir or not Path(d_dir.strip()).is_dir():
            raise gr.Error("Enter a valid images folder.")
        if not manager.is_downloaded("sd15"):
            raise gr.Error("Download sd15 in Models first.")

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
            job.append_log("Stopping & exporting...")
        return _poll()

    def _poll():
        job = state.lora_job
        if job.error:
            st_txt = f"**Error:** {job.error}"
        elif job.running:
            pct = int(100 * job.last_step / max(1, job.total_steps))
            st_txt = f"**Running** (`{job.phase}`) · {job.last_step}/{job.total_steps} ({pct}%) · Loss `{job.last_loss:.4f}`"
        elif job.phase in ("done", "stopped"):
            st_txt = f"**{job.phase.capitalize()}** · {job.last_step}/{job.total_steps} · `{job.checkpoint_path}`"
        else:
            st_txt = "Idle"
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
