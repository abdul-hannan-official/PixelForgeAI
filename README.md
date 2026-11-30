# PixelForge AI

A **100% local AI image-generation studio** in Python, engineered specifically for
4 GB VRAM GPUs (**NVIDIA GTX 1050**, Windows 10, i7-7700HQ, 16 GB RAM). No paid
external image APIs — all generation, inpainting, from-scratch diffusion training,
and LoRA fine-tuning run locally on your machine.

---

## Quick Start (Windows)

1. **First-time setup** (already completed if `.venv` exists): double-click `setup.bat`
2. **Launch Studio UI:** double-click **`run.bat`** (or run `.venv\Scripts\python.exe app.py`)
3. Open **http://127.0.0.1:7860** in your browser.

---

## Features (All Verified on GTX 1050 4 GB VRAM)

| Feature | Where | Measured GTX 1050 Performance |
|---|---|---|
| **Text-to-Image (SD 1.5 fp16)** | `✨ Generate` tab | 512×512, 20 steps: **48.1 s** (2.08 GB VRAM) |
| **Fast Mode (LCM-LoRA + TAESD)** | `✨ Generate` tab | 512×512, 6 steps: **13.8–15.6 s** (2.21 GB VRAM) |
| **Image-to-Image & Inpainting** | `✨ Generate` tab | 512×512: **15.7–19.1 s** (2.08–2.21 GB VRAM) |
| **Negative Prompts, Samplers, Seeds, Batches** | `✨ Generate` tab | 7 samplers + LCM, auto OOM recovery |
| **History & Embedded PNG Metadata** | `🖼 History` tab | SQLite index + A1111/JSON PNG metadata, favorites, search |
| **Model Manager (Explicit Downloads)** | `📦 Models` tab | Curated 4 GB catalog, resumable downloads, SHA-256 & safetensors integrity checks, local `.safetensors` import |
| **Educational From-Scratch Diffusion** | `🧪 Train from Scratch` tab | 3.65M UNet, 32×32: **0.215 s/step**, **564 MB VRAM**, resumable checkpoints |
| **SD 1.5 LoRA Fine-Tuning** | `🎛 LoRA Fine-Tuning` tab | Cached latents/CLIP + frozen fp16 UNet + grad checkpointing: **~3.1 s/step**, **2.15 GB VRAM** at 384² & 512² |
| **Hardware & Memory Profile Control** | `⚙ Settings & Hardware` tab | `auto`, `balanced` (2.72 GB), `low_vram` (2.08 GB), `minimal` (0.76 GB), `cpu` |

---

## Project Layout & Storage

- **Source code (Git):** this repository (never stores large model weights or outputs).
- **Data directory (outside Git, configurable in `config.yaml`):** `D:\PixelForgeData`
  - `models\` — Hugging Face cache (`hf\`) & imported `.safetensors` checkpoints (`imported\`)
  - `lora\` — imported & trained (`trained\`) LoRA adapters
  - `outputs\` — dated PNG folders + `history.db`
  - `datasets\` — training datasets
  - `checkpoints\` — resumable from-scratch & LoRA checkpoints

---

## Useful Commands

```powershell
# Verify environment, CUDA, and GPU
.\.venv\Scripts\python.exe scripts\check_env.py

# Run automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# Inspect / download / SHA-256 verify catalog models
.\.venv\Scripts\python.exe scripts\download_model.py --list
.\.venv\Scripts\python.exe scripts\download_model.py --verify sd15 lcm_lora_sd15 taesd --hashes

# Benchmark all generation modes on GPU
.\.venv\Scripts\python.exe scripts\benchmark.py
```

---

## Documentation

- [User Guide](docs/USER_GUIDE.md) — walkthrough of Dashboard and all 6 studio tabs, offline use, and GTX 1050 tips
- [From-Scratch Diffusion Guide](docs/scratch_training.md) — how diffusion works and training tutorials
- [Hardware & Benchmark Report](HARDWARE_REPORT.md) — full system audit & measured benchmarks
- [Project Plan](PROJECT_PLAN.md) — architecture, pinned versions, and milestone log
- [Final Audit Report](FINAL_AUDIT_REPORT.md) — independent production-readiness audit results
- [UI Redesign Report](UI_REDESIGN_REPORT.md) — initial dark studio redesign log
- [Skill-Based UI Redesign Report](SKILL_BASED_UI_REDESIGN_REPORT.md) — UI/UX Pro Max design-system implementation (`design-system/pixelforge-ai/MASTER.md`)
