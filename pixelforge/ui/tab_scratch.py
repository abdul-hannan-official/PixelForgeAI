"""Educational From-Scratch Diffusion Training tab."""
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


def _run_choices() -> list[tuple[str, str]]:
    runs = list_runs()
    if not runs:
        return [("No trained checkpoints yet", "")]
    return [(f"{r['run_name']} (step {r['step']})", r["latest_checkpoint"]) for r in runs]


def build_scratch_tab(state: AppState) -> dict:
    gr.Markdown(
        "### Educational Diffusion Model (Train from Scratch)\n"
        "Trains a compact PyTorch UNet + DDPM noise schedule from scratch on your GTX 1050 "
        "(no pretrained weights needed). Use `synthetic` for a fast colored-shapes demo (~5–15 min for 2,000–3,000 steps)."
    )

    with gr.Row():
        with gr.Column(scale=5):
            run_name = gr.Textbox(value="shapes_tiny", label="Run Name (checkpoint folder)")
            data_dir = gr.Textbox(value="synthetic", label="Dataset Folder (or 'synthetic' for built-in shapes demo)")
            with gr.Row():
                preset = gr.Dropdown(choices=["tiny", "small"], value="tiny", label="Model Preset (tiny=32px 3.6M, small=64px 25M)")
                beta_sched = gr.Dropdown(choices=["linear", "cosine"], value="cosine", label="Noise Schedule")
            with gr.Row():
                steps = gr.Number(value=2000, precision=0, label="Total Steps")
                batch_size = gr.Slider(4, 64, value=32, step=4, label="Batch Size")
                lr = gr.Number(value=2e-4, label="Learning Rate")
            with gr.Row():
                class_cond = gr.Checkbox(value=True, label="Class-conditional (subfolders = classes)")
                use_amp = gr.Checkbox(value=True, label="fp16 AMP (CUDA)")
                resume = gr.Checkbox(value=True, label="Resume from latest checkpoint")
            with gr.Row():
                start_btn = gr.Button("▶ Start / Resume Training", variant="primary")
                stop_btn = gr.Button("⏹ Stop & Save Checkpoint", variant="stop")
                poll_btn = gr.Button("↻ Refresh Progress")

        with gr.Column(scale=5):
            status_md = gr.Markdown("Idle.")
            with gr.Row():
                sample_img = gr.Image(label="Latest Sample Grid", interactive=False, height=260)
                loss_img = gr.Image(label="Training Loss Curve", interactive=False, height=260)
            logs_box = gr.Textbox(label="Training Log", lines=7, interactive=False)

    gr.Markdown("---\n### Sample from a Trained Scratch Checkpoint")
    with gr.Row():
        ckpt_dd = gr.Dropdown(choices=_run_choices(), value=_run_choices()[0][1], label="Trained Checkpoint", scale=3)
        refresh_ckpts_btn = gr.Button("↻ Refresh Checkpoints", scale=1)
    with gr.Row():
        samp_n = gr.Slider(1, 16, value=9, step=1, label="Images")
        samp_steps = gr.Slider(10, 100, value=50, step=5, label="DDIM Steps")
        samp_class = gr.Textbox(value="all", label="Class Label ('all', class name, or empty)")
        samp_cfg = gr.Slider(1.0, 5.0, value=2.0, step=0.5, label="CFG Scale")
        samp_seed = gr.Number(value=42, precision=0, label="Seed")
    samp_btn = gr.Button("🎨 Sample Grid", variant="primary")
    samp_out = gr.Image(label="Generated Samples", interactive=False, height=320)

    def _start(r_name, d_dir, pre, b_sch, st, bs, lr_val, c_cond, amp, res):
        job = state.scratch_job
        if state.any_training_running():
            raise gr.Error("A training job is already running.")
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
            if info.get("sample_path"):
                job.sample_path = info["sample_path"]
            if info.get("last_sample"):
                job.sample_path = info["last_sample"]
            if info.get("loss_plot_path"):
                job.loss_plot_path = info["loss_plot_path"]
            if info.get("loss_plot"):
                job.loss_plot_path = info["loss_plot"]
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
            st_txt = f"❌ **Error:** {job.error}"
        elif job.running:
            st_txt = (f"🏃 **Running** (`{job.phase}`) · Step **{job.last_step} / {job.total_steps}** · "
                      f"Loss: `{job.last_loss:.4f}`")
        elif job.phase in ("done", "stopped"):
            st_txt = (f"✅ **{job.phase.capitalize()}** at step **{job.last_step} / {job.total_steps}** · "
                      f"Loss: `{job.last_loss:.4f}` · Checkpoint: `{job.checkpoint_path}`")
        else:
            st_txt = "Idle."
        s_img = job.sample_path if job.sample_path and Path(job.sample_path).is_file() else None
        l_img = job.loss_plot_path if job.loss_plot_path and Path(job.loss_plot_path).is_file() else None
        return st_txt, s_img, l_img, "\n".join(job.logs[-40:])

    def _do_sample(ck_path, n, st, cls_lbl, cfg_s, sd):
        if not ck_path or not Path(ck_path).is_file():
            raise gr.Error("Select a valid trained checkpoint first.")
        if state.any_training_running():
            raise gr.Error("Wait for training to stop before sampling.")
        model = load_for_inference(ck_path)
        lbl = (cls_lbl or "").strip() or None
        if lbl and lbl.isdigit():
            lbl = int(lbl)
        imgs = sample(model, n=int(n), steps=int(st), sampler="ddim", class_label=lbl,
                      guidance=float(cfg_s) if lbl is not None else 1.0, seed=int(sd))
        return make_grid(imgs, scale=max(1, 96 // imgs[0].size[0]))

    start_btn.click(
        _start,
        inputs=[run_name, data_dir, preset, beta_sched, steps, batch_size, lr, class_cond, use_amp, resume],
        outputs=[status_md, sample_img, loss_img, logs_box],
    )
    stop_btn.click(_stop, outputs=[status_md, sample_img, loss_img, logs_box])
    poll_btn.click(_poll, outputs=[status_md, sample_img, loss_img, logs_box])
    refresh_ckpts_btn.click(lambda: gr.update(choices=_run_choices(), value=_run_choices()[0][1]), outputs=[ckpt_dd])
    samp_btn.click(_do_sample, inputs=[ckpt_dd, samp_n, samp_steps, samp_class, samp_cfg, samp_seed], outputs=[samp_out])

    return {"ckpt_dd": ckpt_dd}
