# PixelForge AI

A **100% local AI image-generation and diffusion training studio** written in Python, engineered specifically for consumer **4 GB VRAM GPUs** (verified on an **NVIDIA GeForce GTX 1050 4 GB**, Windows 10, Intel Core i7-7700HQ, 16 GB RAM).

Zero paid or remote image-generation APIs — all Text-to-Image, Image-to-Image, masked Inpainting, from-scratch DDPM training, and SD 1.5 LoRA fine-tuning run completely offline on your local machine.

![PixelForge AI Dark Glassmorphism Dashboard](docs/screenshots/dashboard_dark.png)

<details>
<summary>View Light Mode Glassmorphism Dashboard</summary>

![PixelForge AI Light Glassmorphism Dashboard](docs/screenshots/dashboard_light.png)

</details>

---

## Project Overview

PixelForge AI combines a modern **Dual-Mode Apple / macOS Glassmorphism** desktop studio UI (`Gradio 6`) with a memory-optimized `PyTorch` + `Diffusers` inference and training backend:

- **100% Offline Inference:** Every model load uses `local_files_only=True` and has been verified live under `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- **Explicit-Only Model Downloads:** Nothing downloads automatically at startup; downloads require explicit user confirmation and run SHA-256 + `.safetensors` header integrity verification.
- **4 GB VRAM Engineering:** Half-precision (`fp16`), sequential/model CPU offloading, attention & VAE slicing, and automatic Out-Of-Memory (OOM) profile step-down (`balanced` → `low_vram` → `minimal`).
- **Dual Educational Training Pipelines:** Both a pure-PyTorch **from-scratch DDPM** trainer (zero `diffusers` dependency) and a **4 GB cached-latent SD 1.5 LoRA** fine-tuning pipeline.

---

## Main Features

| Workspace | Capabilities | Verified GTX 1050 Performance |
|---|---|---|
| **Dashboard** | Live GPU/VRAM/Storage KPIs, Quick Launch presets, Recent Creations gallery, Dark/Light glassmorphism toggle | Instant (`127.0.0.1:7860`) |
| **Generate** | Text-to-Image, Image-to-Image, brush-masked Inpainting, negative prompts, 7 samplers + LCM, seeds, batches, starter prompt chips, Send-to-Img2Img / Inpaint | **512×512 T2I (20 st):** `48.1 s` (`2.08 GB`)<br>**Fast LCM (6 st):** `15.6 s` (`2.21 GB`)<br>**LCM + TAESD (6 st):** `13.8 s` (`2.21 GB`)<br>**Img2Img / Inpaint:** `15.7–19.1 s` |
| **History** | SQLite search & favorites, Recipe Inspector, Save Copy, Open Folder, safe scoped deletion, embedded PNG JSON metadata inspector | Auto-saves every render + recipe |
| **Models** | Curated 4 GB catalog cards, remote manifest inspector, explicit opt-in resumable downloads, SHA-256 verification, local `.safetensors` import | `sd15` (`1.99 GiB`), `lcm_lora_sd15` (`128.4 MiB`), `taesd` (`9.3 MiB`) |
| **Scratch** | Pure-PyTorch educational DDPM trainer (`tiny` 32px / `small` 64px UNet), cosine/linear schedules, live EMA grids & loss curve, checkpoint resume & DDIM sampler | **3.65M UNet (32×32):** `0.215 s/step`, `563.8 MB` VRAM |
| **LoRA** | 3-stage cached-latent SD 1.5 LoRA trainer (`384`/`512`, rank `4–16`, gradient checkpointing, min-SNR loss), live loss monitor, `.safetensors` export & inventory | **384² / 512²:** `~3.1 s/step`, `2.11–2.15 GB` VRAM |
| **Settings** | Live CUDA/VRAM telemetry, one-click `Unload VRAM`, memory profiles (`auto`, `balanced`, `low_vram`, `minimal`, `cpu`), persistent `config.yaml` defaults | Zero OOMs across all modes |

---

## Technologies & Libraries Used

Pinned and verified in [`requirements.txt`](requirements.txt):

- **Runtime:** Python `3.12.10`
- **Deep Learning:** `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118`, `diffusers==0.43.0`, `transformers==5.24.1`, `accelerate==1.16.0`, `peft==0.22.0`, `safetensors==0.8.0`, `huggingface_hub==2.5.0`
- **Frontend & UI:** `gradio==6.32.0` + custom Dual-Mode UI/UX Pro Max Glassmorphism theme (`pixelforge/ui/theme.py`, `design-system/pixelforge-ai/MASTER.md`)
- **Imaging, Storage & Testing:** `pillow==13.0.0`, `numpy==2.5.4`, `PyYAML==6.0.4`, `sqlite3` (stdlib), `pytest==9.2.0`

---

## System Requirements

### Verified Target Environment
- **OS:** Windows 10 (64-bit)
- **GPU:** NVIDIA CUDA GPU with **4 GB+ VRAM** (tested on **GTX 1050 4 GB**, Pascal `sm_61`, Driver `472.19` with PyTorch `cu118`) — CPU fallback is also supported via `cpu` profile
- **CPU / RAM:** Intel Core i7-7700HQ (or equivalent 4-core CPU) and **16 GB RAM**
- **Storage:** ~5–10 GB free for `.venv` and curated SD 1.5 fp16 models (stored outside Git in a configurable data directory such as `D:\PixelForgeData`)

> **Note on CUDA builds:** `requirements.txt` pins `cu118` wheels for compatibility with Pascal GPUs and NVIDIA Driver `472.19`. Newer drivers can keep `cu118` or use a matching CUDA wheel.

---

## Installation

### Option 1 — One-Click Windows Setup
Double-click [`setup.bat`](setup.bat) to create `.venv` (Python 3.12), install all pinned packages from `requirements.txt`, and run `scripts/check_env.py`.

### Option 2 — Manual Setup (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip wheel setuptools
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_env.py
```

Copy [`config.example.yaml`](config.example.yaml) to `config.yaml` (gitignored) if you want to customize `data_dir` or default generation parameters, or configure them inside the **Settings** tab.

---

## How to Run the Application

- **Windows shortcut:** Double-click [`run.bat`](run.bat)
- **Command line:**
  ```powershell
  .\.venv\Scripts\python.exe app.py
  ```
- Open **http://127.0.0.1:7860** in your browser.

Optional CLI flags (`app.py --help`):
```powershell
.\.venv\Scripts\python.exe app.py --host 127.0.0.1 --port 7860 --no-browser
```

---

## Model Setup & Download Instructions

No model weights are included in this Git repository and **no model downloads automatically**.

### Recommended 4 GB Starter Models
| Catalog Key | Model | Provenance | Size | Purpose |
|---|---|---|---:|---|
| `sd15` | Stable Diffusion 1.5 (fp16) | Downloaded Pretrained (`OpenRAIL-M`) | 2.13 GB (`1.99 GiB`) | Primary T2I / Img2Img / Inpaint / LoRA base |
| `lcm_lora_sd15` | LCM-LoRA for SD 1.5 | Downloaded Pretrained Adapter (`OpenRAIL++`) | 0.13 GB (`128.4 MiB`) | 4–8 step Fast Mode (~3.1× speedup) |
| `taesd` | TAESD Tiny VAE | Downloaded Pretrained Decoder (`MIT`) | 0.01 GB (`9.3 MiB`) | Lightweight low-VRAM fast decoder |

### Download via GUI
1. Open the **Models** tab.
2. Select a model key (`sd15`, `lcm_lora_sd15`, `taesd`).
3. Click **Inspect** to view remote file sizes and license terms.
4. Check **Confirm download to `<data_dir>/models`** and click **Download**.
5. Click **Verify SHA-256** anytime to validate file integrity.

### Download via CLI
```powershell
# List catalog entries and local status
.\.venv\Scripts\python.exe scripts\download_model.py --list

# Explicitly download and verify SHA-256 hashes
.\.venv\Scripts\python.exe scripts\download_model.py --download sd15 lcm_lora_sd15 taesd --confirm --verify-hashes

# Re-verify integrity offline
.\.venv\Scripts\python.exe scripts\download_model.py --verify sd15 lcm_lora_sd15 taesd --hashes
```

You can also import existing local `.safetensors` SD 1.5 checkpoints or LoRA files directly in the **Models** tab.

---

## Educational From-Scratch DDPM Training

Implemented purely in PyTorch (`pixelforge/training/scratch/`, **zero `diffusers` dependency**) to demonstrate how diffusion models work from first principles:

- **Architecture (`unet.py`):** Compact UNet (`tiny`: `32×32`, **3.65M parameters**, base channels `48`, multipliers `(1, 2, 2)`, self-attention at `8×8`, sinusoidal timestep embeddings, class conditioning with null class for CFG).
- **Diffusion Math (`schedule.py`):** 1,000-step `cosine` (or `linear`) beta schedule, one-step `q_sample` forward noising, MSE noise-prediction objective, EMA (`0.999`), and 50-step DDIM sampling.
- **Verified Experiment (`shapes_demo`):** Trained on **600 synthetic `32×32` geometric shapes** (`circle`, `square`, `triangle`) for **800 steps** (including mid-run resume from step `600` → `800`) on GTX 1050:
  - Peak VRAM: **563.8 MB** · Speed: **0.215 s/step** · Loss: `0.6570` (step 100) → **`0.0208`** (step 800).
- See [`docs/scratch_training.md`](docs/scratch_training.md) for tutorials and CLI usage. *(This educational `32×32` model proves diffusion mechanics and is not a photorealistic general image generator.)*

---

## LoRA Fine-Tuning (4 GB VRAM Pipeline)

Implemented in `pixelforge/training/lora/trainer.py` using a **3-stage cached-latent workflow** so SD 1.5 fine-tuning fits comfortably inside 4 GB VRAM:

1. **Cache VAE Latents → Unload VAE** (frees ~400 MB VRAM).
2. **Cache CLIP Text Embeddings → Unload CLIP** (frees ~500 MB VRAM).
3. **Train LoRA on Frozen fp16 UNet:** Injects `PEFT` rank-`4`..`16` LoRA adapters (`to_q`, `to_k`, `to_v`, `to_out.0`, **0.80M trainable fp32 parameters**) with gradient checkpointing and min-SNR loss weighting (`snr_gamma=5.0`).
4. **Export `.safetensors`:** Exports lightweight (~`1.56 MB`) adapters to `<data_dir>/lora/trained/` that load immediately in the **Generate** workspace.

Verified on GTX 1050 at `384×384` (**2.11 GB** VRAM, `3.06 s/step`) and `512×512` (**2.15 GB** VRAM, `3.13 s/step`).

---

## Project Folder Structure

```text
PixelForgeAI/
├── app.py                          # Main CLI & Gradio 6 application entry point
├── run.bat                         # Windows quick launcher
├── setup.bat                       # Windows virtual environment & dependency setup
├── requirements.txt                # Pinned Python 3.12 / PyTorch cu118 dependencies
├── config.example.yaml             # Template configuration (copy to config.yaml)
├── pixelforge/
│   ├── config.py                   # Paths, settings loader & config.yaml persistence
│   ├── device.py                   # CUDA/VRAM detection & memory profiles
│   ├── history.py                  # SQLite gallery index & embedded PNG metadata
│   ├── engine/
│   │   ├── generator.py            # Offline SD 1.5 T2I / Img2Img / Inpaint + OOM step-down
│   │   ├── memory.py               # CPU offloading, attention/VAE slicing, fp16 helpers
│   │   └── schedulers.py           # 7 diffusion samplers + LCM scheduler builder
│   ├── models/
│   │   ├── catalog.py              # Curated 4 GB model manifest & license metadata
│   │   └── manager.py              # Explicit opt-in downloads, SHA-256 & local imports
│   ├── training/
│   │   ├── scratch/                # Pure-PyTorch DDPM (unet, schedule, dataset, trainer)
│   │   └── lora/                   # 4 GB cached-latent SD 1.5 LoRA trainer
│   └── ui/
│       ├── main.py                 # Dual-Mode macOS floating toolbar & 7-tab app shell
│       ├── state.py                # Shared AppState & GPU mutual exclusion
│       ├── theme.py                # UI/UX Pro Max Dual-Mode Glassmorphism CSS/JS & SVGs
│       ├── tab_dashboard.py        # Hero, live KPIs, Quick Launch & Recent Creations
│       ├── tab_generate.py         # T2I / Img2Img / Inpaint studio & Studio Canvas
│       ├── tab_history.py          # Searchable gallery & PNG metadata inspector
│       ├── tab_models.py           # Catalog cards, SHA-256 verification & imports
│       ├── tab_scratch.py          # Scratch DDPM config, live monitor & DDIM sampler
│       ├── tab_lora.py             # LoRA Studio config, live monitor & adapter table
│       └── tab_settings.py         # Hardware telemetry, Unload VRAM & studio defaults
├── scripts/
│   ├── check_env.py                # Environment, CUDA & sm_61 health check
│   ├── download_model.py           # CLI model inspector, downloader & SHA-256 verifier
│   └── benchmark.py                # Automated multi-mode GTX 1050 benchmark suite
├── tests/
│   ├── test_core.py                # Config, profiles, history, schedulers & OOM recovery
│   ├── test_models.py              # Catalog, download guard, resumable download & SHA-256
│   ├── test_scratch.py             # UNet shapes, noise schedule math & CPU train/resume
│   └── test_ui_and_lora.py         # Inpaint masks, Gradio app build, UI checks & LoRA pairs
├── design-system/pixelforge-ai/
│   └── MASTER.md                   # UI/UX Pro Max Dual-Mode Glassmorphism design tokens
└── docs/
    ├── USER_GUIDE.md               # End-to-end user walkthrough
    ├── scratch_training.md         # From-scratch diffusion math & tutorial
    └── screenshots/                # Live Dark & Light mode studio screenshots
```

Data directories (`models/`, `lora/`, `outputs/`, `datasets/`, `checkpoints/`, `history.db`) live outside Git in your configured `data_dir` (e.g., `D:\PixelForgeData`).

---

## Testing & Verification

```powershell
# 1. Verify Python, PyTorch CUDA 11.8, GPU sm_61 & disk space
.\.venv\Scripts\python.exe scripts\check_env.py

# 2. Run the full automated test suite (20 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 3. Verify package consistency
.\.venv\Scripts\python.exe -m pip check
```

All **20 / 20** tests pass (`test_core.py`, `test_models.py`, `test_scratch.py`, `test_ui_and_lora.py`). Full audit evidence is documented in [`FINAL_AUDIT_REPORT.md`](FINAL_AUDIT_REPORT.md) and [`HARDWARE_REPORT.md`](HARDWARE_REPORT.md).
