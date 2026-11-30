"""Educational From-Scratch Diffusion Training workspace."""
from __future__ import annotations

import threading
from pathlib import Path

import gradio as gr

from ..training.scratch import (
    ScratchTrainer,
    TrainConfig,
    list_runs,
    load_for_inference,
    make_grid,
    sample,
)
from .state import AppState
from .theme import section_header, status_callout


def _run_choices() -> list[tuple[str, str]]:
    runs = list_runs()
    if not runs:
        return [("No trained checkpoints yet", "")]
    return [(f"{r['run_name']} (step {r['step']})", r["latest_checkpoint"]) for r in runs]


def _runs_table() -> list[list]:
    runs = list_runs()
    if not runs:
        return [["—", "0", "No checkpoints saved yet — start a run above"]]
    return [[r["run_name"], str(r["step"]), r["latest_checkpoint"]] for r in runs]


def build_scratch_tab(state: AppState) -> dict:
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "From-Scratch Diffusion Trainer",
                    "Compact PyTorch UNet + DDPM/DDIM — trains in ~564 MB VRAM with zero pretrained weights",
                    badge="Educational",
                    icon="scratch",
                    badge_tone="violet",
                )
            )
            run_name = gr.Textbox(
                value="shapes_tiny",
                label="Run Name",
                info="Checkpoint directory name under checkpoints/scratch/.",
            )
            data_dir = gr.Textbox(
                value="synthetic",
                label="Dataset Folder",
                info="Enter 'synthetic' for the built-in 3-class shapes demo, or a local image folder path.",
            )
            with gr.Row():
                preset = gr.Dropdown(
                    choices=[("tiny (32px · 3.65M)", "tiny"), ("small (64px · 25M)", "small")],
                    value="tiny",
                    label="Model Preset",
                    scale=2,
                )
                beta_sched = gr.Dropdown(
                    choices=["cosine", "linear"],
                    value="cosine",
                    label="Noise Schedule",
                    scale=1,
                )
            with gr.Row():
                steps = gr.Number(value=2000, precision=0, label="Total Steps")
                lr = gr.Number(value=2e-4, label="Learning Rate")
            batch_size = gr.Slider(
                4, 64, value=32, step=4,
                label="Batch Size",
                info="32–64 for tiny (32px); 8–16 for small (64px) on 4 GB VRAM.",
            )
            with gr.Row():
                class_cond = gr.Checkbox(value=True, label="Class-conditional (subfolders)")
                use_amp = gr.Checkbox(value=True, label="fp16 AMP (CUDA)")
                resume = gr.Checkbox(value=True, label="Resume latest checkpoint")
            with gr.Row():
                start_btn = gr.Button("Start / Resume Training", variant="primary", scale=2)
                stop_btn = gr.Button("Stop & Save", variant="stop", scale=1)
                poll_btn = gr.Button("Refresh", variant="secondary", scale=1)

        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Live Progress & Visualizations",
                    "Periodic EMA sample grids, training loss curve, and step telemetry",
                    icon="activity",
                )
            )
            status_md = gr.Markdown(
                "**Idle.** Configure a training run on the left and click **Start / Resume Training**. "
                "Any loaded inference model is unloaded automatically so training gets the full 4 GB VRAM.",
                elem_classes=["pf-status-bar"],
            )
            with gr.Row():
                sample_img = gr.Image(label="Latest EMA Sample Grid", interactive=False, height=270)
                loss_img = gr.Image(label="Training Loss Curve", interactive=False, height=270)
            logs_box = gr.Textbox(
                label="Training Log",
                placeholder="Step loss, s/step timing, and peak VRAM logs appear here during training...",
                lines=6,
                interactive=False,
            )

    with gr.Column(elem_classes=["pf-panel"]):
        gr.HTML(
            section_header(
                "Checkpoint Manager & Sampler",
                "Inspect saved runs and generate fresh DDIM sample grids from any checkpoint",
                icon="checkpoint",
            )
        )
        runs_df = gr.Dataframe(
            headers=["Run Name", "Latest Step", "Checkpoint Path"],
            value=_runs_table(),
            interactive=False,
        )
        with gr.Row(elem_classes=["pf-align-row"]):
            ckpt_dd = gr.Dropdown(choices=_run_choices(), value=_run_choices()[0][1], label="Selected Checkpoint", scale=4)
            refresh_ckpts_btn = gr.Button("Refresh", variant="secondary", scale=1)
        with gr.Row():
            samp_n = gr.Slider(1, 16, value=9, step=1, label="Images")
            samp_steps = gr.Slider(10, 100, value=50, step=5, label="DDIM Steps")
            samp_class = gr.Textbox(value="all", label="Class ('all', name, or blank)")
            samp_cfg = gr.Slider(1.0, 5.0, value=2.0, step=0.5, label="CFG Scale")
            samp_seed = gr.Number(value=42, precision=0, label="Seed")
        with gr.Row():
            with gr.Column(scale=3):
                samp_btn = gr.Button("Sample Grid from Checkpoint", variant="primary")
                gr.HTML(
                    status_callout(
                        "info",
                        "Sampling Tip",
                        "Use class 'all' to compare every trained class side-by-side in one grid.",
                    )
                )
            with gr.Column(scale=7):
                samp_out = gr.Image(label="Generated Checkpoint Samples", interactive=False, height=300)

    def _start(r_name, d_dir, pre, b_sch, st, bs, lr_val, c_cond, amp, res):
        job = state.scratch_job
        if state.any_training_running():
            raise gr.Error("A training job is already running. Stop it first before starting another.")
        state.ensure_gpu_free_for_training()

        cfg = TrainConfig(
            run_name=(r_name or "scratch_run").strip(),
            data_dir=(d_dir or "synthetic").strip(),
            preset=pre,
            class_conditional=bool(c_cond),
            steps=max(10, int(st)),
            batch_size=int(bs),
            lr=float(lr_val),
            beta_schedule=b_sch,
            use_amp=bool(amp),
            sample_every=max(100, int(st) // 4),
            save_every=max(200, int(st) // 2),
            resume=bool(res),
        )
        job.logs.clear()
        job.error = None
        job.phase = "starting"
        job.last_step = 0
        job.total_steps = cfg.steps

        def on_progress(step, total, loss, info):
            job.last_step = step
            job.total_steps = total
            job.last_loss = loss
            job.phase = info.get("phase", "train")
            if info.get("sample_path") or info.get("last_sample"):
                job.sample_path = info.get("sample_path") or info.get("last_sample")
            if info.get("loss_plot_path") or info.get("loss_plot"):
                job.loss_plot_path = info.get("loss_plot_path") or info.get("loss_plot")
            if info.get("checkpoint_path") or info.get("last_checkpoint"):
                job.checkpoint_path = info.get("checkpoint_path") or info.get("last_checkpoint")

        trainer = ScratchTrainer(cfg, progress_callback=on_progress, log_fn=job.append_log)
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
        job = state.scratch_job
        if job.trainer is not None and job.running:
            job.trainer.request_stop()
            job.append_log("Stop requested — finishing current step and saving checkpoint...")
        return _poll()

    def _poll():
        job = state.scratch_job
        if job.error:
            st_txt = f"**Error:** {job.error} — check dataset folder path and try again."
        elif job.running:
            pct = int(100 * job.last_step / max(1, job.total_steps))
            st_txt = (
                f"**Running** (`{job.phase}`) · Step **{job.last_step} / {job.total_steps}** ({pct}%) · "
                f"Loss: `{job.last_loss:.4f}`"
            )
        elif job.phase in ("done", "stopped"):
            st_txt = (
                f"**{job.phase.capitalize()}** at step **{job.last_step} / {job.total_steps}** · "
                f"Loss: `{job.last_loss:.4f}` · Checkpoint: `{job.checkpoint_path}`"
            )
        else:
            st_txt = "**Idle.**"
        s_img = job.sample_path if job.sample_path and Path(job.sample_path).is_file() else None
        l_img = job.loss_plot_path if job.loss_plot_path and Path(job.loss_plot_path).is_file() else None
        return st_txt, s_img, l_img, "\n".join(job.logs[-40:])

    def _do_sample(ck_path, n, st, cls_lbl, cfg_s, sd):
        if not ck_path or not Path(ck_path).is_file():
            raise gr.Error("Select a valid trained checkpoint first.")
        if state.any_training_running():
            raise gr.Error("Wait for active training to stop before sampling.")
        model = load_for_inference(ck_path)
        lbl = (cls_lbl or "").strip() or None
        if lbl and lbl.isdigit():
            lbl = int(lbl)
        imgs = sample(model, n=int(n), steps=int(st), sampler="ddim", class_label=lbl,
                      guidance=float(cfg_s) if lbl is not None else 1.0, seed=int(sd))
        return make_grid(imgs, scale=max(1, 96 // imgs[0].size[0]))

    def _refresh_ckpts():
        choices = _run_choices()
        return gr.update(choices=choices, value=choices[0][1]), _runs_table()

    start_btn.click(
        _start,
        inputs=[run_name, data_dir, preset, beta_sched, steps, batch_size, lr, class_cond, use_amp, resume],
        outputs=[status_md, sample_img, loss_img, logs_box],
    )
    stop_btn.click(_stop, outputs=[status_md, sample_img, loss_img, logs_box])
    poll_btn.click(_poll, outputs=[status_md, sample_img, loss_img, logs_box])
    refresh_ckpts_btn.click(_refresh_ckpts, outputs=[ckpt_dd, runs_df])
    samp_btn.click(_do_sample, inputs=[ckpt_dd, samp_n, samp_steps, samp_class, samp_cfg, samp_seed], outputs=[samp_out])

    return {"ckpt_dd": ckpt_dd}
