"""Unit tests for PixelForge core modules (no large model downloads required)."""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image


def test_config_and_paths(tmp_path, monkeypatch):
    from pixelforge.config import Paths, Settings

    monkeypatch.setenv("PIXELFORGE_DATA", str(tmp_path / "pf_data"))
    s = Settings.load()
    assert Path(s.data_dir) == tmp_path / "pf_data"
    p = Paths(s.data_dir).ensure()
    for sub in (p.models, p.hf_cache, p.imported, p.lora, p.outputs, p.datasets, p.checkpoints):
        assert sub.is_dir()


def test_device_profiles():
    from pixelforge.device import (
        DeviceInfo,
        auto_profile,
        get_device_info,
        next_lower_profile,
        resolve_profile,
    )

    info = get_device_info()
    assert isinstance(info.summary, str) and len(info.summary) > 0

    assert auto_profile(DeviceInfo(False, "CPU", 0.0, 0.0, None, "2.7.1", None)) == "cpu"
    assert auto_profile(DeviceInfo(True, "GTX 1050", 4.0, 3.8, (6, 1), "2.7.1", "11.8")) == "low_vram"
    assert auto_profile(DeviceInfo(True, "RTX", 8.0, 7.5, (8, 6), "2.7.1", "11.8")) == "balanced"
    assert auto_profile(DeviceInfo(True, "Tiny", 2.0, 1.8, (6, 1), "2.7.1", "11.8")) == "minimal"

    assert next_lower_profile("balanced") == "low_vram"
    assert next_lower_profile("low_vram") == "minimal"
    assert next_lower_profile("minimal") is None
    assert next_lower_profile("cpu") is None
    assert resolve_profile("cpu") == "cpu"


def test_catalog_and_download_guard():
    from pixelforge.models import catalog, manager

    assert "sd15" in catalog.CATALOG
    assert "lcm_lora_sd15" in catalog.CATALOG
    assert "taesd" in catalog.CATALOG
    assert catalog.get("sd15").variant == "fp16"

    # Must NEVER silently download without confirm=True
    with pytest.raises(PermissionError):
        manager.download("sd15", confirm=False)


def test_manager_import_validation(tmp_path, monkeypatch):
    from pixelforge.config import Paths
    from pixelforge.models import manager

    paths = Paths(tmp_path / "data").ensure()
    monkeypatch.setattr(manager, "PATHS", paths)

    bad = tmp_path / "model.ckpt"
    bad.write_bytes(b"unsafe")
    with pytest.raises(ValueError):
        manager.import_checkpoint(bad)
    with pytest.raises(ValueError):
        manager.import_lora(bad)

    good = tmp_path / "custom.safetensors"
    good.write_bytes(b"fake-safetensors")
    dst = manager.import_checkpoint(good)
    assert dst.exists() and dst.parent == paths.imported
    assert good.exists()  # original file untouched

    with pytest.raises(FileExistsError):
        manager.import_checkpoint(good)

    good_lora = tmp_path / "style.safetensors"
    good_lora.write_bytes(b"fake-lora")
    ldst = manager.import_lora(good_lora)
    assert ldst.exists() and ldst.parent == paths.lora
    loras = manager.list_loras()
    assert len(loras) == 1 and loras[0].name == "style"


def test_history_roundtrip(tmp_path):
    from pixelforge.history import History, read_png_params

    hist = History(out_dir=tmp_path / "outputs")
    assert hist.count() == 0

    img = Image.new("RGB", (64, 64), (120, 40, 200))
    params = {
        "prompt": "a red apple on a wooden table",
        "negative_prompt": "blurry",
        "mode": "txt2img",
        "model": "sd15",
        "width": 64,
        "height": 64,
        "steps": 20,
        "guidance": 7.0,
        "sampler": "DPM++ 2M Karras",
    }
    item = hist.save(img, params, seed=42, seconds=1.5)
    assert item.id == 1
    assert Path(item.path).exists()
    assert hist.count() == 1

    # PNG embedded metadata roundtrip
    meta = read_png_params(item.path)
    assert meta is not None
    assert meta["prompt"] == "a red apple on a wooden table"
    assert meta["seed"] == 42

    # Search & favorite
    assert len(hist.list(search="apple")) == 1
    assert len(hist.list(search="nonexistent")) == 0
    assert hist.toggle_favorite(item.id) is True
    assert len(hist.list(favorites_only=True)) == 1

    # Delete removes entry and file inside outputs dir
    saved_path = Path(item.path)
    hist.delete(item.id, delete_file=True)
    assert hist.count() == 0
    assert not saved_path.exists()


def test_engine_helpers_and_schedulers():
    from pixelforge.engine.generator import GenerationRequest, snap8
    from pixelforge.engine.schedulers import SAMPLER_NAMES, SAMPLERS, make_scheduler

    assert snap8(515) == 512
    assert snap8(100) == 256
    assert snap8(2048) == 1024

    req = GenerationRequest(prompt="sunset", loras=[("D:/loras/my_style.safetensors", 0.7)])
    pub = req.public_dict()
    assert "init_image" not in pub
    assert pub["loras"] == [["my_style", 0.7]]

    assert "DPM++ 2M Karras" in SAMPLER_NAMES
    assert "LCM" in SAMPLERS
    base_cfg = {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012,
                "beta_schedule": "scaled_linear"}
    for name in SAMPLERS:
        sched = make_scheduler(name, base_cfg)
        assert sched is not None


def test_generator_oom_stepdown(monkeypatch):
    import torch
    from pixelforge.engine.generator import GenerationRequest, GenerationResult, Generator

    gen = Generator(profile="cpu")
    gen.profile = "balanced"
    monkeypatch.setattr(gen, "load", lambda _k: None)

    tried_profiles: list[str] = []

    def fake_run(req, on_step, warnings):
        tried_profiles.append(gen.profile)
        if gen.profile != "minimal":
            raise torch.cuda.OutOfMemoryError("mock OOM")
        return GenerationResult(
            images=[Image.new("RGB", (64, 64))], seeds=[1], request=req,
            seconds=0.1, seconds_per_step=0.1, steps_run=1,
            profile=gen.profile, peak_vram_gb=0.5, warnings=warnings,
        )

    monkeypatch.setattr(gen, "_run", fake_run)
    res = gen.generate(GenerationRequest(prompt="test", model="sd15"))
    assert tried_profiles == ["balanced", "low_vram", "minimal"]
    assert res.profile == "minimal"
    assert len(res.warnings) == 2
