"""Safe mock tests for Model Catalog & Model Manager (downloads ZERO real models)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from pixelforge.config import PATHS, Paths
from pixelforge.models import catalog, manager


def _create_mock_sd15_snapshot(root: Path) -> dict[str, dict]:
    """Create all 13 required SD 1.5 fp16 files with valid JSON & tiny safetensors."""
    manifest_files: dict[str, dict] = {}
    for rel in catalog.get("sd15").allow_patterns:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".json"):
            target.write_text(json.dumps({"mock": True, "file": rel}), encoding="utf-8")
        elif rel.endswith(".safetensors"):
            save_file({"weight": torch.zeros((2, 2), dtype=torch.float16)}, str(target))
        else:
            target.write_text("mock tokenizer vocab line\n", encoding="utf-8")
        size = target.stat().st_size
        sha = hashlib.sha256(target.read_bytes()).hexdigest() if rel.endswith(".safetensors") else None
        manifest_files[rel] = {"size": size, "sha256": sha}
    return manifest_files


def test_default_model_storage_path():
    import os
    from pixelforge.config import PROJECT_ROOT
    if not os.environ.get("PIXELFORGE_DATA"):
        expected_root = Path("D:/PixelForgeData") if Path("D:/").exists() else PROJECT_ROOT / "data"
        assert PATHS.models == expected_root / "models"
        assert PATHS.hf_cache == expected_root / "models" / "hf"
    assert PATHS.models.is_dir()


def test_catalog_entries_complete_and_valid():
    for key, e in catalog.CATALOG.items():
        assert e.key == key
        assert e.size_bytes > 0 and e.size_gb > 0
        assert len(e.allow_patterns) >= 1
        assert e.license and e.license_notes
        # Ensure we never pull legacy unsafe .ckpt / .bin weights
        for pat in e.allow_patterns:
            assert not pat.endswith(".ckpt")
            assert not pat.endswith(".bin")

    sd15 = catalog.get("sd15")
    assert sd15.repo_id == "stable-diffusion-v1-5/stable-diffusion-v1-5"
    assert sd15.variant == "fp16"
    assert len(sd15.allow_patterns) == 13
    assert "unet/diffusion_pytorch_model.fp16.safetensors" in sd15.allow_patterns
    assert "text_encoder/model.fp16.safetensors" in sd15.allow_patterns
    assert "vae/diffusion_pytorch_model.fp16.safetensors" in sd15.allow_patterns


def test_download_requires_confirm_and_disk_space(tmp_path, monkeypatch):
    paths = Paths(tmp_path / "pf").ensure()
    monkeypatch.setattr(manager, "PATHS", paths)

    with pytest.raises(PermissionError):
        manager.download("sd15", confirm=False)

    # Simulate low disk space (0.5 GB free)
    monkeypatch.setattr(
        manager.shutil, "disk_usage",
        lambda _p: SimpleNamespace(total=10**10, used=95 * 10**8, free=5 * 10**8),
    )
    with pytest.raises(OSError, match="Not enough disk space"):
        manager.download("sd15", confirm=True)


def test_mock_resumable_download_progress_and_integrity(tmp_path, monkeypatch):
    paths = Paths(tmp_path / "pf").ensure()
    monkeypatch.setattr(manager, "PATHS", paths)

    repo_dir = paths.hf_cache / "models--stable-diffusion-v1-5--stable-diffusion-v1-5"
    snap_dir = repo_dir / "snapshots" / "mockrev123"
    blobs_dir = repo_dir / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    # Simulate an interrupted partial download (.incomplete blob)
    partial = blobs_dir / "abc123.incomplete"
    partial.write_bytes(b"partial-data")
    assert manager.list_incomplete("sd15") == [partial]

    captured_kwargs = {}
    progress_events: list[tuple[float, str]] = []

    def fake_snapshot_download(repo_id, **kwargs):
        captured_kwargs.update(kwargs)
        # Exercise the real tqdm_class progress relay
        tqdm_cls = kwargs.get("tqdm_class")
        assert tqdm_cls is not None
        bar = tqdm_cls(total=1000, unit="B", name="huggingface_hub.snapshot_download", disable=True)
        bar.update(400)
        bar.update(600)
        bar.close()
        _create_mock_sd15_snapshot(snap_dir)
        partial.unlink()  # resume completed
        return str(snap_dir)

    # Pre-build expected manifest from what fake_snapshot_download creates
    probe_dir = tmp_path / "probe"
    expected = _create_mock_sd15_snapshot(probe_dir)
    fake_remote = manager.RemoteModelInfo(
        key="sd15",
        name=catalog.get("sd15").name,
        repo_id=catalog.get("sd15").repo_id,
        revision="mockrev123",
        gated=False,
        private=False,
        license="CreativeML OpenRAIL-M",
        files=[manager.RemoteFileInfo(k, v["size"], v["sha256"]) for k, v in expected.items()],
        total_bytes=sum(v["size"] for v in expected.values()),
        destination=repo_dir,
    )

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(manager, "inspect_remote", lambda key: fake_remote)

    out_path = manager.download(
        "sd15",
        confirm=True,
        verify_hashes=True,
        progress=lambda frac, msg: progress_events.append((frac, msg)),
    )
    assert out_path == snap_dir
    # Resumable download setting preserved
    assert captured_kwargs["force_download"] is False
    assert captured_kwargs["cache_dir"] == str(paths.hf_cache)
    # Progress callback reported Resuming + intermediate bytes + verified 100%
    assert progress_events[0][0] == 0.0 and "Resuming" in progress_events[0][1]
    assert any(0.3 <= f <= 0.5 for f, _ in progress_events)
    assert progress_events[-1][0] == 1.0 and "verified" in progress_events[-1][1]
    assert manager.list_incomplete("sd15") == []

    # Manifest written & full SHA-256 verification succeeds
    rep = manager.verify_integrity("sd15", snapshot_dir=snap_dir, check_hashes=True)
    assert rep.ok is True
    assert rep.files_checked == 13
    assert rep.safetensors_checked == 3
    assert rep.sha256_checked == 3
    assert rep.errors == []

    # Safe delete removes only the cached repo inside PATHS.hf_cache
    manager.delete("sd15")
    assert not repo_dir.exists()


def test_integrity_catches_corruption_missing_and_tampering(tmp_path, monkeypatch):
    paths = Paths(tmp_path / "pf").ensure()
    monkeypatch.setattr(manager, "PATHS", paths)

    snap_dir = tmp_path / "mock_sd15"
    manifest = _create_mock_sd15_snapshot(snap_dir)

    # 1. Baseline valid
    ok_rep = manager.verify_integrity("sd15", snapshot_dir=snap_dir, check_hashes=True,
                                      expected_files=manifest)
    assert ok_rep.ok is True

    # 2. Corrupt JSON config
    cfg_file = snap_dir / "unet" / "config.json"
    orig_cfg = cfg_file.read_text(encoding="utf-8")
    cfg_file.write_text("{broken json", encoding="utf-8")
    rep_json = manager.verify_integrity("sd15", snapshot_dir=snap_dir, check_hashes=False)
    assert rep_json.ok is False
    assert any("Corrupt JSON" in e for e in rep_json.errors)
    cfg_file.write_text(orig_cfg, encoding="utf-8")

    # 3. Corrupt / truncated safetensors archive
    vae_file = snap_dir / "vae" / "diffusion_pytorch_model.fp16.safetensors"
    orig_vae = vae_file.read_bytes()
    vae_file.write_bytes(b"NOT_A_VALID_SAFETENSORS_FILE")
    rep_st = manager.verify_integrity("sd15", snapshot_dir=snap_dir, check_hashes=False)
    assert rep_st.ok is False
    assert any("Corrupt safetensors" in e for e in rep_st.errors)
    vae_file.write_bytes(orig_vae)

    # 4. Valid safetensors with different tensor values -> SHA-256 mismatch
    save_file({"weight": torch.ones((2, 2), dtype=torch.float16)}, str(vae_file))
    rep_sha = manager.verify_integrity("sd15", snapshot_dir=snap_dir, check_hashes=True,
                                       expected_files=manifest)
    assert rep_sha.ok is False
    assert any("SHA-256 mismatch" in e for e in rep_sha.errors)
    vae_file.write_bytes(orig_vae)

    # 5. Missing required file
    vae_file.unlink()
    rep_miss = manager.verify_integrity("sd15", snapshot_dir=snap_dir, check_hashes=False)
    assert rep_miss.ok is False
    assert any("Missing required file" in e for e in rep_miss.errors)
