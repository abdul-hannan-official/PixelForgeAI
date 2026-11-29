"""Command-line interface.

Train:
    python -m pixelforge.training.scratch --data synthetic --preset tiny --steps 4000
    python -m pixelforge.training.scratch --data D:/my_images --preset small --uncond --run-name faces

Sample from a checkpoint:
    python -m pixelforge.training.scratch --sample path/to/ckpt_step0004000.pt --n 16 --class-label circle
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .trainer import ScratchTrainer, TrainConfig, load_for_inference, make_grid, sample


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m pixelforge.training.scratch",
                                description="Train a small diffusion model from scratch.")
    p.add_argument("--data", default="synthetic", help="image folder, or 'synthetic' (shapes demo)")
    p.add_argument("--preset", default="tiny", choices=["tiny", "small"])
    p.add_argument("--run-name", default=None, help="default: <data name>_<preset>")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--uncond", action="store_true", help="ignore subfolders (unconditional model)")
    p.add_argument("--beta-schedule", default="linear", choices=["linear", "cosine"])
    p.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision")
    p.add_argument("--cpu", action="store_true", help="force CPU")
    p.add_argument("--sample-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--no-resume", action="store_true", help="start fresh even if checkpoints exist")
    p.add_argument("--synthetic-n", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", default=None, help="checkpoint root (default: data dir/checkpoints/scratch)")
    # sampling mode
    p.add_argument("--sample", metavar="CKPT", default=None, help="only sample from this checkpoint")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    p.add_argument("--sample-steps", type=int, default=50)
    p.add_argument("--class-label", default=None, help="class name/index, or 'all'")
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--out", default="scratch_samples.png")
    a = p.parse_args(argv)

    if a.sample:
        model = load_for_inference(a.sample, device="cpu" if a.cpu else None)
        label = a.class_label
        if label is not None and label.isdigit():
            label = int(label)
        imgs = sample(model, n=a.n, steps=a.sample_steps, sampler=a.sampler, class_label=label,
                      guidance=a.guidance if label is not None else 1.0, seed=a.seed)
        make_grid(imgs, scale=max(1, 64 // imgs[0].size[0])).save(a.out)
        print(f"Saved {len(imgs)} samples to {Path(a.out).resolve()}")
        return 0

    run_name = a.run_name or f"{'shapes' if a.data == 'synthetic' else Path(a.data).name}_{a.preset}"
    cfg = TrainConfig(run_name=run_name, data_dir=a.data, preset=a.preset, image_size=a.image_size,
                      class_conditional=not a.uncond, steps=a.steps, batch_size=a.batch_size, lr=a.lr,
                      beta_schedule=a.beta_schedule, use_amp=not a.no_amp,
                      device="cpu" if a.cpu else "auto", sample_every=a.sample_every,
                      save_every=a.save_every, resume=not a.no_resume, synthetic_n=a.synthetic_n,
                      seed=a.seed, out_root=a.out_root)
    trainer = ScratchTrainer(cfg)
    try:
        trainer.train()
    except KeyboardInterrupt:  # Ctrl+C → the loop already saved recent checkpoints
        print("Interrupted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
