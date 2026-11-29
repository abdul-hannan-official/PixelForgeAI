"""PixelForge educational diffusion model, trainable from scratch.

Public API (what the GUI uses)::

    from pixelforge.training.scratch import (
        TrainConfig, ScratchTrainer, load_for_inference, sample,
        make_synthetic_shapes, list_runs, latest_checkpoint, PRESETS)

See ``docs/scratch_training.md`` for a beginner-friendly walkthrough.
"""
from .dataset import ImageFolderDataset, make_synthetic_shapes, tensor_to_pil
from .schedule import NoiseSchedule, make_betas
from .trainer import (ScratchTrainer, TrainConfig, latest_checkpoint, list_checkpoints, list_runs,
                      load_for_inference, make_grid, plot_loss, sample)
from .unet import PRESETS, UNet, build_unet, count_parameters, timestep_embedding

__all__ = [
    "TrainConfig", "ScratchTrainer", "load_for_inference", "sample", "make_grid", "plot_loss",
    "list_runs", "list_checkpoints", "latest_checkpoint",
    "ImageFolderDataset", "make_synthetic_shapes", "tensor_to_pil",
    "NoiseSchedule", "make_betas",
    "UNet", "build_unet", "PRESETS", "count_parameters", "timestep_embedding",
]
