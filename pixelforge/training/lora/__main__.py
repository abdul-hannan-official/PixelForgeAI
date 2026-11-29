"""CLI for 4 GB VRAM SD 1.5 LoRA fine-tuning.

Usage:
  .venv\\Scripts\\python -m pixelforge.training.lora --data D:/my_dataset --prompt "a photo in sks style" --steps 200
"""
from __future__ import annotations

import argparse

from .trainer import LoRAConfig, LoRATrainer


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m pixelforge.training.lora",
                                description="Train an SD 1.5 LoRA adapter on 4 GB VRAM.")
    p.add_argument("--data", required=True, help="Folder of training images (optional .txt captions)")
    p.add_argument("--run-name", default="my_style_lora")
    p.add_argument("--base-model", default="sd15")
    p.add_argument("--prompt", default="a photo in sks style", help="Fallback caption when no .txt sidecar")
    p.add_argument("--resolution", type=int, default=384, help="384 recommended on 4 GB; 512 experimental")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)

    cfg = LoRAConfig(
        run_name=a.run_name,
        data_dir=a.data,
        base_model=a.base_model,
        instance_prompt=a.prompt,
        resolution=a.resolution,
        rank=a.rank,
        alpha=a.rank,
        steps=a.steps,
        grad_accum=a.grad_accum,
        lr=a.lr,
        seed=a.seed,
    )
    LoRATrainer(cfg).train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
