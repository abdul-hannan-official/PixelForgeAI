# PixelForge AI — Final Independent Audit Report

_Audit date: 2026-11-30. Audited against live source code, automated test suite, and GTX 1050 hardware execution._

## Executive Verdict

**PASS — Ready for Local Production Use on GTX 1050 (4 GB VRAM / Windows 10).**

All 9 development phases were independently verified against source code and live execution. During the audit, **4 genuine defects** (1 real runtime bug when switching to `img2img`/`inpaint` with TAESD enabled, 1 duplicate-output Gradio UI wiring bug, 1 hardcoded path string in a UI label, and 1 machine-specific path assumption in a test) were identified, fixed minimally without disturbing working code, and re-verified.

---

## 1. Phase-by-Phase Verification Matrix

| Phase | Scope | Evidence & Verification Status |
|---|---|---|
| **1. Hardware & environment audit** | `HARDWARE_REPORT.md`, `PROJECT_PLAN.md` | ✅ Verified against live `nvidia-smi` (driver `472.19`, GTX 1050 4096 MiB), `Get-CimInstance` (Windows 10, i7-7700HQ, 16 GB RAM), disk space (`C:` 21 GB free, `D:` 95.6 GB free), and `scripts/check_env.py`. |
| **2. Python venv & dependencies** | `.venv`, `requirements.txt`, `scripts/check_env.py` | ✅ Verified: `Python 3.12.10`, `torch 2.7.1+cu118`, `CUDA 11.8`, `sm_61` present in arch list, fp16 matmul ok; `pip check` → `No broken requirements found`; AST import scan confirmed every required third-party import is pinned in `requirements.txt`. |
| **3. Model catalog & manager** | `pixelforge/models/catalog.py`, `manager.py`, `scripts/download_model.py`, `tests/test_models.py` | ✅ Verified: `sd15` (1.99 GiB, 13 files), `lcm_lora_sd15` (0.13 GiB, 1 file), `taesd` (0.01 GiB, 2 files) present in `D:\PixelForgeData\models\hf`; live SHA-256 + `safetensors` header verification passed via both CLI and Models UI tab; explicit confirmation guard verified (`PermissionError` / `gr.Error`). |
| **4. Image-generation backend** | `pixelforge/engine/generator.py`, `memory.py`, `schedulers.py`, `scripts/benchmark.py` | ✅ Verified on GTX 1050: T2I (48.1 s, 2.08 GB VRAM), Fast LCM (15.6 s, 2.21 GB), LCM+TAESD (13.8 s, 2.21 GB), Img2Img (19.1 s, 2.08 GB), Inpaint (15.7 s, 2.21 GB), Balanced full-GPU (13.1 s, 2.72 GB). Fixed TAESD + `from_pipe` bug and re-verified offline Img2Img+TAESD (10.0 s, 2.21 GB). |
| **5. Graphical user interface** | `app.py`, `pixelforge/ui/*` | ✅ Verified live via Gradio 6.32 server (`HTTP 200`, 40 endpoints) across all 6 tabs (details in §4 below). |
| **6. Educational from-scratch DDPM** | `pixelforge/training/scratch/*`, `docs/scratch_training.md`, `tests/test_scratch.py` | ✅ Verified: 3.65M `tiny` UNet trained 600 steps → resumed to 800 steps on GTX 1050 (`0.215 s/step`, `563.8 MB` VRAM, loss `0.6570 → 0.0208`); checkpoint sampling verified via live Train from Scratch UI tab. |
| **7. LoRA fine-tuning** | `pixelforge/training/lora/*`, `pixelforge/ui/tab_lora.py` | ✅ Verified on GTX 1050: 384×384 (`3.06 s/step`, `2.11 GB` VRAM, loss `0.0102 → 0.0051`) and 512×512 (`3.13 s/step`, `2.15 GB` VRAM); exported `.safetensors` loaded back into `Generator` with verified visual effect (`mean_abs_pixel_diff = 23.27`). |
| **8. History, editing & models UI** | `pixelforge/history.py`, `tab_history.py`, `tab_models.py`, `tab_generate.py` | ✅ Verified: SQLite + embedded PNG metadata roundtrip, search, favorites, safe deletion scoped inside `outputs/`, PNG metadata inspector, inpaint brush mask extraction, Send-to-Img2Img & Send-to-Inpaint wiring. |
| **9. Testing, optimization & packaging** | `tests/*`, `run.bat`, `setup.bat`, `README.md`, `docs/USER_GUIDE.md` | ✅ Verified: **20 / 20 `pytest`** passed, `check_env.py` passed, `pip check` clean, `app.py --help` clean, Git repo tracks source only. |

---

## 2. Local-Only, No-Paid-API & Explicit-Download Audit

Static scan across all **38 Python files** and **3 config/batch files** (excluding `.venv`/`.git`):

- **Paid / remote image-generation APIs:** **0 occurrences** (checked `openai`, `replicate`, `stability.ai/v`, `midjourney`, `dalle`, `anthropic`, API keys).
- **Direct HTTP/network client libraries (`requests`, `urllib`, `httpx`, `aiohttp`, `curl`, `wget`):** **0 occurrences** in application code.
- **Hardcoded user/machine paths (`C:\Users\...`, username):** **0 occurrences** in source code.
- **Explicit download enforcement:**
  - Every `from_pretrained` / `from_single_file` call in `generator.py` and `training/lora/trainer.py` explicitly sets `local_files_only=True`.
  - `_snapshot_path()` in `manager.py` sets `local_files_only=True`.
  - `manager.download()` is the sole download call site and strictly requires `confirm=True` (raises `PermissionError` otherwise); the Models tab enforces an unchecked-by-default confirmation checkbox (`gr.Error` if unchecked).
- **Offline inference proof:** Executed live Gradio Text-to-Image and Image-to-Image generations with **`HF_HUB_OFFLINE=1`** and **`TRANSFORMERS_OFFLINE=1`** set in the environment — both completed cleanly on GPU with zero network access.

---

## 3. Defects Found During Audit & Fixes Applied

| # | Severity | File | Defect Found | Fix & Verification |
|---|---|---|---|---|
| 1 | **High** | `pixelforge/engine/generator.py` | Switching to `img2img` or `inpaint` while Tiny VAE (`TAESD`) was enabled raised `ValueError` inside `cls.from_pipe(self.base)` because `from_pipe` expects `AutoencoderKL`, not `AutoencoderTiny`. | Passed `vae=self._vae_full` into `cls.from_pipe(...)` and moved `_sync_vae()` after `_pipe_for()`. Re-verified live offline `img2img` with TAESD enabled (`10.0 s`, `2.21 GB` VRAM). |
| 2 | **Medium** | `pixelforge/ui/tab_generate.py` | `send_i2i_btn` and `send_inp_btn` listed `init_img` / `inpaint_editor` twice in `outputs=[...]`. | Merged value + visibility into a single `gr.update(value=..., visible=True)` per component. Re-verified live `/_send_to_i2i` and `/_send_to_inpaint` calls. |
| 3 | **Low** | `pixelforge/ui/tab_models.py` | Confirmation checkbox label hardcoded `D:\PixelForgeData\models` instead of active `PATHS.models`. | Updated label to `f"... into {PATHS.models}"`. |
| 4 | **Low** | `tests/test_models.py` | `test_default_model_storage_path` hardcoded `D:/PixelForgeData/models`, failing if `PIXELFORGE_DATA` is set or `D:` is absent. | Made assertion respect `PIXELFORGE_DATA` and `D:/` existence; also added `test_generator_oom_stepdown` in `tests/test_core.py`. |

---

## 4. Live 6-Tab GUI, Error Handling, VRAM & Restart Verification

Executed live against the Gradio 6.32 server (`http://127.0.0.1:7871`) under `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1`:

- **Tab 1 (`✨ Generate`):**
  - Empty prompt rejected cleanly with `gr.Error("Please enter a prompt first.")`.
  - Offline Text-to-Image (`512×512`, Fast+TAESD, 4 steps): **19.4 s**, **2.21 GB peak VRAM**, saved PNG + SQLite record.
  - Offline Image-to-Image (`512×512`, Fast+TAESD, strength 0.55): **10.0 s**, **2.21 GB peak VRAM**.
  - `Send to Img2Img` and `Send to Inpaint` buttons returned valid mode/component updates.
- **Tab 2 (`🖼 History`):** Search filter (`"lighthouse"`) returned generated records; PNG Metadata Inspector parsed embedded JSON metadata (`seed=1234`, prompt verified); safe deletion cleaned up temporary audit images.
- **Tab 3 (`📦 Models`):** Unconfirmed download rejected cleanly (`gr.Error`); live SHA-256 verification on `sd15` passed (`13 files, 3 safetensors headers valid, 3 SHA-256 checksums matched, 2035.3 MiB`).
- **Tab 4 (`🧪 Train from Scratch`):** Live sampling from trained `shapes_demo/ckpt_step0000800.pt` returned a valid generated grid image through the UI endpoint.
- **Tab 5 (`🎛 LoRA Fine-Tuning`):** Nonexistent training folder rejected cleanly with `gr.Error("Enter an existing folder containing training images.")`.
- **Tab 6 (`⚙ Settings & Hardware`):** `Unload Model & Free VRAM` unloaded SD 1.5 cleanly and verified `torch.cuda.memory_allocated() == 0`.
- **OOM Recovery:** Verified via `test_generator_oom_stepdown` (`balanced → low_vram → minimal` automatic step-down with user warnings).
- **Restart Behavior:** Closed server on port `7871`, launched a fresh `create_app()` instance on the same port `7871` → `HTTP 200`, SQLite history persisted cleanly across restart.

---

## 5. Final Automated Verification Results

- **`scripts/check_env.py`:** `ALL CHECKS PASSED` (`Python 3.12.10`, `torch 2.7.1+cu118`, `CUDA 11.8`, `GTX 1050 sm_61`, `D:\PixelForgeData` 95.6 GB free).
- **`pip check`:** `No broken requirements found.`
- **`pytest -v`:** **20 passed, 0 failed** (24.28 s), 1 upstream deprecation warning inside `diffusers`'s `EulerAncestralDiscreteScheduler` (`np.array(..., copy=False)` under NumPy 2.x; harmless).

---

## 6. Known Limitations & Non-Blocking Items

1. **4 GB VRAM / 16 GB RAM ceiling:** SDXL, SD 3.x, FLUX, and full-UNet DreamBooth exceed hardware capacity and are intentionally excluded.
2. **Driver `472.19` lock-in:** PyTorch must remain on `cu118` (`2.7.1+cu118`) unless the Windows NVIDIA driver is upgraded (requires user approval; not needed for PixelForge).
3. **LoRA resume:** From-scratch DDPM training supports full mid-run optimizer/EMA resume; LoRA training exports `.safetensors` checkpoints on interval/stop, but does not yet resume AdamW optimizer state mid-run.
4. **Upstream library notices (non-blocking):**
   - `diffusers` emits a benign `EulerAncestralDiscreteScheduler` NumPy 2.x `DeprecationWarning` and a `No LoRA keys associated to CLIPTextModel` notice when loading UNet-only LoRAs (like LCM-LoRA).
   - `bitsandbytes` is not installed (not needed — LoRA training runs at `2.15 GB` VRAM with standard AdamW because base UNet weights are frozen fp16 and only 0.80M LoRA weights are trainable).
5. **Single-user local binding:** The app binds to `127.0.0.1` by default (local machine only) with no network authentication; do not expose `--host 0.0.0.0` on untrusted networks.
