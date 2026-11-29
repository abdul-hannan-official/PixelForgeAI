"""Unit and smoke tests for the educational from-scratch diffusion module."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from pixelforge.training.scratch import (
    ImageFolderDataset,
    NoiseSchedule,
    ScratchTrainer,
    TrainConfig,
    build_unet,
    count_parameters,
    latest_checkpoint,
    load_for_inference,
    make_synthetic_shapes,
    sample,
)


def test_unet_shapes_and_presets():
    m_tiny = build_unet("tiny", num_classes=3)
    assert 1_000_000 < count_parameters(m_tiny) < 10_000_000
    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([0, 500])
    y = torch.tensor([0, 2])
    out = m_tiny(x, t, y)
    assert out.shape == x.shape
    # Unconditional fallback (y=None uses null_class)
    out_null = m_tiny(x, t, None)
    assert out_null.shape == x.shape

    m_uncond = build_unet("tiny", num_classes=None)
    assert m_uncond.null_class is None
    assert m_uncond(x, t).shape == x.shape

    m_small = build_unet("small", num_classes=None)
    assert 10_000_000 < count_parameters(m_small) < 40_000_000
    x64 = torch.randn(1, 3, 64, 64)
    assert m_small(x64, torch.tensor([10])).shape == x64.shape


@pytest.mark.parametrize("kind", ["linear", "cosine"])
def test_noise_schedule_math(kind):
    sched = NoiseSchedule(num_timesteps=200, beta_schedule=kind)
    ac = sched.alphas_cumprod
    assert ac.shape == (200,)
    # Monotonically decreasing from near 1 to near 0
    assert torch.all(ac[:-1] > ac[1:])
    assert float(ac[0]) > 0.99
    assert float(ac[-1]) < 0.05

    x0 = torch.ones(4, 3, 16, 16)
    noise = torch.randn_like(x0)
    t_low = torch.zeros(4, dtype=torch.long)
    t_high = torch.full((4,), 199, dtype=torch.long)
    x_low = sched.q_sample(x0, t_low, noise)
    x_high = sched.q_sample(x0, t_high, noise)
    assert torch.allclose(x_low, x0, atol=0.15)
    assert float(x_high.mean().abs()) < 0.5

    # Exact inversion: predict_x0_from_eps recovers x0
    rec = sched.predict_x0_from_eps(x_low, t_low, noise)
    assert torch.allclose(rec, x0, atol=1e-4)


def test_synthetic_dataset(tmp_path):
    ds_dir = make_synthetic_shapes(tmp_path / "shapes", n=18, size=32, seed=7)
    ds = ImageFolderDataset(ds_dir, image_size=32, class_conditional=True)
    assert len(ds) == 18
    assert ds.class_names == ["circle", "square", "triangle"]
    x, y = ds[0]
    assert x.shape == (3, 32, 32)
    assert -1.0 <= float(x.min()) <= float(x.max()) <= 1.0
    assert y in (0, 1, 2)


def test_cpu_train_resume_and_sample(tmp_path):
    events = []
    cfg = TrainConfig(
        run_name="smoke",
        data_dir="synthetic",
        preset="tiny",
        image_size=16,
        class_conditional=True,
        steps=6,
        batch_size=4,
        num_timesteps=50,
        use_amp=False,
        device="cpu",
        log_every=2,
        sample_every=6,
        save_every=6,
        num_sample_images=4,
        sample_steps=4,
        synthetic_n=12,
        out_root=str(tmp_path / "ckpts"),
        model_overrides={"base_channels": 16, "channel_mults": (1, 2), "attn_resolutions": (8,)},
    )
    trainer = ScratchTrainer(cfg, progress_callback=lambda s, T, l, info: events.append((s, info.get("phase"))),
                             log_fn=None)
    summary = trainer.train()
    assert summary["step"] == 6
    assert Path(summary["last_checkpoint"]).is_file()
    assert Path(summary["last_sample"]).is_file()
    assert Path(summary["loss_plot"]).is_file()
    assert any(p == "done" for _, p in events)

    # Resume for 4 more steps -> reaches step 10
    cfg2 = TrainConfig(**{**cfg.__dict__, "steps": 10, "resume": True})
    trainer2 = ScratchTrainer(cfg2, log_fn=None)
    summary2 = trainer2.train()
    assert summary2["step"] == 10
    assert summary2["steps_this_session"] == 4
    assert summary2["resumed_from"] is not None

    # Load for inference and sample PIL images
    ck = latest_checkpoint(tmp_path / "ckpts" / "smoke")
    assert ck is not None
    model = load_for_inference(ck, device="cpu")
    imgs = sample(model, n=3, steps=4, sampler="ddim", class_label="all", guidance=1.5, seed=1)
    assert len(imgs) == 3
    assert all(isinstance(im, Image.Image) and im.size == (16, 16) for im in imgs)
