# PixelForge AI — Verified Project Facts & Evidence Ledger

_Compiled & verified directly from project source code, configuration files, checkpoints, and live hardware execution on 2026-12-02. Every slide in `PixelForge_AI_Project_Presentation.pptx` and every explanation in `PixelForge_AI_Roman_Urdu_Study_Guide.docx` adheres strictly to these verified facts._

---

## 1. Project Identity & Purpose

- **Project Name:** PixelForge AI (`v0.1.0`)
- **Type:** 100% locally running AI image-generation and educational diffusion training desktop studio (Python + PyTorch + Hugging Face Diffusers + Gradio 6).
- **Core Rule Verified:** Zero paid or remote image-generation APIs (`0` occurrences of OpenAI/Stability/Replicate/Midjourney API calls across all 38 Python source files; verified under `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1`).
- **Source Repository:** Git-tracked source only (no model weights, datasets, or outputs committed).
- **Data Storage Directory:** `D:\PixelForgeData` (configurable via `config.yaml` or `PIXELFORGE_DATA`; **95.54 GB** free on `D:`).

---

## 2. Verified Hardware & Software Environment

Source: `HARDWARE_REPORT.md`, `requirements.txt`, `scripts/check_env.py`, live runtime check:

| Component | Verified Value |
|---|---|
| Operating System | Microsoft Windows 10 Home 22H2 (64-bit, build 19045) |
| CPU | Intel Core i7-7700HQ @ 2.80 GHz (4 cores / 8 threads) |
| System RAM | 15.9 GB (16 GB installed) |
| Dedicated GPU | NVIDIA GeForce GTX 1050, **4,096 MiB (4.0 GB) VRAM**, Pascal architecture (`sm_61`, no Tensor Cores, no bf16; ~3.30 GB free at idle) |
| Display GPU | Intel HD Graphics 630 (drives display, keeping CUDA compute headroom available) |
| NVIDIA Driver | `472.19` (runs CUDA 11.8 via minor-version compatibility) |
| Python | `3.12.10` inside isolated `.venv` |
| Deep Learning Stack | `torch 2.7.1+cu118`, `torchvision 0.22.1+cu118`, `diffusers 0.43.0`, `transformers 5.24.1`, `accelerate 1.16.0`, `peft 0.22.0`, `safetensors 0.8.0`, `huggingface_hub 2.5.0` |
| UI & Utilities | `gradio 6.32.0`, `Pillow 13.0.0`, `numpy 2.5.4`, `PyYAML 6.0.4`, `pytest 9.2.0` |
| Test Suite Status | **20 / 20 `pytest` tests passing**, `scripts/check_env.py` `ALL CHECKS PASSED`, `pip check` clean |
| Saved Local Gallery | **16 saved PNGs** in SQLite History DB (`D:\PixelForgeData\outputs\2026-11-30\`, IDs up to `#22`) + Phase 4 benchmark showcase outputs |

---

## 3. Verified AI Models & Strict Provenance Distinction

| Component | Provenance (Who Trained It?) | Exact Source / Location | Exact Verified Size | Role in PixelForge AI |
|---|---|---|---|---|
| **Stable Diffusion 1.5 (fp16)** (`sd15`) | **Downloaded Pretrained Model** (NOT trained by our team) | `stable-diffusion-v1-5/stable-diffusion-v1-5` (`D:\PixelForgeData\models\hf`), CreativeML OpenRAIL-M | **1.99 GiB** (2.13 GB, 13 files, 3 safetensors, SHA-256 verified) | Primary general-purpose text-to-image, image-to-image, inpainting, and LoRA base model |
| **LCM-LoRA for SD 1.5** (`lcm_lora_sd15`) | **Downloaded Pretrained Adapter** (NOT a standalone image model) | `latent-consistency/lcm-lora-sdv1-5`, OpenRAIL++ | **128.4 MiB** (0.13 GiB, 1 safetensors, SHA-256 verified) | Acceleration LoRA adapter enabling 4–8 step Fast Mode (~3.1× faster) |
| **TAESD** (`taesd`) | **Downloaded Pretrained Tiny VAE Decoder** | `madebyollin/taesd`, MIT License | **9.3 MiB** (0.01 GiB, 2 files, SHA-256 verified) | Fast, lightweight latent-to-pixel decoder for quicker previews/drafts |
| **Scratch DDPM (`shapes_demo`)** | **Trained From Scratch by Our Team** | `D:\PixelForgeData\checkpoints\scratch\shapes_demo\ckpt_step0000800.pt` (also `shapes_tiny` at step 494) | **3.65M parameters** (`56 MB` checkpoint incl. EMA & optimizer) | Educational diffusion model proving DDPM forward/reverse math on 32×32 geometric shapes (NOT a general-purpose photorealistic generator) |
| **LoRA Adapter (`Mercedes.safetensors`)** | **Fine-Tuned by Our Team** on top of pretrained SD 1.5 | `D:\PixelForgeData\lora\trained\Mercedes.safetensors` | **1.56 MB** (`0.80M` trainable UNet LoRA params, rank 4) | Custom LoRA adapter proof-of-concept fine-tuned on 26 local Mercedes images (512×512, 39 steps) |

Additional curated catalog models available for explicit opt-in download (NOT currently downloaded): `sd15_inpaint` (2.13 GB), `bk_sdm_small` (2.76 GB), `sd_turbo` (2.58 GB, non-commercial). Large models (`SDXL`, `SD 3.x`, `FLUX`) are excluded because they exceed 4 GB VRAM and 16 GB RAM.

---

## 4. Verified Generation Benchmarks (GTX 1050 4 GB VRAM)

Source: `D:\PixelForgeData\outputs\benchmark_phase4\benchmark_summary.json` & `HARDWARE_REPORT.md` (warm model load: **8.48 s**, zero OOMs):

| Mode & Settings (512×512) | Memory Profile | Total Time | Speed | Peak VRAM |
|---|---|---:|---:|---:|
| Text-to-Image (20 steps, DPM++ 2M Karras) | `low_vram` | **48.14 s** | 2.41 s/step | **2.08 GB** |
| Text-to-Image Fast / LCM-LoRA (6 steps, CFG 1.5) | `low_vram` | **15.56 s** | 2.59 s/step | **2.21 GB** |
| Text-to-Image Fast / LCM + TAESD (6 steps) | `low_vram` | **13.82 s** | 2.30 s/step | **2.21 GB** |
| Image-to-Image (15 steps, strength 0.6 → 9 effective steps) | `low_vram` | **19.08 s** | 2.12 s/step | **2.08 GB** |
| Inpainting Fast / LCM (6 steps, strength 0.85 → 5 effective steps) | `low_vram` | **15.72 s** | 3.14 s/step | **2.21 GB** |
| Text-to-Image Fast / LCM (6 steps, full GPU resident) | `balanced` | **13.11 s** | 2.19 s/step | **2.72 GB** |
| User gallery runs (25 steps, DPM++ 2M Karras, 512×512) | `low_vram` | **38.1–43.6 s** | ~1.6 s/step | ~2.08 GB |

---

## 5. Verified Training Experiments

### A. From-Scratch Educational DDPM (`pixelforge/training/scratch/`)
- **Architecture (`unet.py`):** Compact UNet (`tiny` preset: `32×32`, base channels `48`, multipliers `(1, 2, 2)`, 2 ResBlocks/level, self-attention at `8×8`, 4 heads, sinusoidal timestep embeddings, GroupNorm + SiLU, class conditioning with null class for CFG). Total parameters: **3.65M**.
- **Noise Schedule (`schedule.py`):** Pure PyTorch DDPM (zero `diffusers` dependency) with 1,000 timesteps, `cosine` beta schedule (also supports `linear`), `q_sample` forward noising, DDPM & 50-step DDIM samplers, CFG scale `2.0`.
- **Dataset (`dataset.py`):** Synthetic geometric shapes dataset generated locally via Pillow — **600 images** at `32×32` across 3 classes (`circle`, `square`, `triangle`, 200 each).
- **Verified Run (`shapes_demo`):** Batch size `32`, AdamW `lr=2e-4`, EMA `0.999`, fp16 AMP + `GradScaler` on GTX 1050:
  - Speed: **0.215 s/step** | Peak VRAM: **563.8 MB** (13.8% of 4 GB)
  - Loss progression: `0.9989` (step 10) → `0.6570` (step 100) → `0.0970` (step 200) → `0.0516` (step 300) → `0.0291` (step 600) → **resumed from `ckpt_step0000600.pt`** → **`0.0208`** (step 800).
  - Real verified artifacts: `step_0000300.png`, `step_0000600.png`, `step_0000800.png`, and `loss.png`.

### B. LoRA Fine-Tuning (`pixelforge/training/lora/`)
- **4 GB VRAM Architecture:** Stage 1 precomputes & caches VAE latents → unloads VAE; Stage 2 precomputes & caches CLIP text embeddings → unloads CLIP; Stage 3 loads ONLY frozen fp16 SD 1.5 UNet (~1.64 GB) + injects PEFT LoRA adapters on attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`, **0.80M fp32 trainable params**) with gradient checkpointing and min-SNR loss weighting (`snr_gamma=5.0`).
- **Verified GPU Benchmarks (Phase 7 probes):**
  - `384×384` (rank 4, `grad_accum=2`, 12 steps): **3.06 s/step**, **2,163.6 MB (2.11 GB) peak VRAM**; loaded back into `Generator` with verified visual difference (`mean_abs_pixel_diff = 23.27` vs base model on identical seed).
  - `512×512` (rank 4, `grad_accum=1`, 3-step probe): **3.13 s/step**, **2,199.3 MB (2.15 GB) peak VRAM**.
- **Verified User Training Run (`Mercedes`):**
  - Dataset: **26 local Mercedes car images**, instance prompt `"mercedes"`, resolution `512×512`, rank `4`, alpha `4`, `grad_accum=4`, `lr=1e-4`.
  - Stopped cleanly via **Stop & Export** at **39 steps** (loss: `0.0976` at step 10 → `0.0741` at step 30 → `0.0897` at step 39).
  - Exported adapter: `D:\PixelForgeData\lora\trained\Mercedes.safetensors` (**1.56 MB**). _(Note: 39 steps is a short proof-of-concept run; full visual specialization typically requires 150–400+ steps.)_

---

## 6. Verified Redesigned GUI Workspaces & Visual Identity

- **Design System:** **UI UX Pro Max × Apple / macOS Dual-Mode Glassmorphism** persisted at `design-system/pixelforge-ai/MASTER.md` and implemented in `pixelforge/ui/theme.py`:
  - **Dark Mode (`.dark`):** Deep Midnight `#060913` canvas + Royal Blue (`#2563EB`) & Warm Sunset Orange (`#EA580C`) dual-orb aurora backdrop, frosted translucent cards (`backdrop-filter: blur(24px) saturate(170%)`), Blue→Sunset Orange hero wordmark, soft-blue tag pills, emerald verified badges.
  - **Light Mode (`.pf-light`):** Frosted Apple Mist `#F6F8FC` canvas + soft Blue & Peach aurora orbs with live Sun/Moon switcher (`#pf-theme-toggle`, persisted in `localStorage`).
  - **Typography & Icons:** `Plus Jakarta Sans` UI sans, `JetBrains Mono` monospace telemetry (`tabular-nums`), crisp `1.5px` stroke inline SVG icons (`aria-hidden="true"`, zero structural emojis), WCAG `>= 4.5:1` contrast, `prefers-reduced-motion`.
- **7 Real Workspaces (`pixelforge/ui/`):**
  1. `Dashboard` (`tab_dashboard.py`) — Capability pill strip, Blue→Orange hero wordmark, 4 centered glass KPI cards (`GPU Compute`, `Active Model`, `Saved PNGs`, `Free Storage`), 2-column Quick Launch presets, 4×2 Recent Creations gallery.
  2. `Generate` (`tab_generate.py`) — Text to Image, Image to Image, Inpaint canvas, Prompt/Negative Prompt, Starter Chips (`Cabin`, `Cyberpunk`, `Watercolor`, `Product`), Base Model & LoRA selector, Fast Mode (LCM), Tiny VAE (TAESD), Parameters accordion, Studio Canvas, To Img2Img / To Inpaint buttons.
  3. `History` (`tab_history.py`) — Search, Favorites filter, 4-column gallery (`16` saved PNGs), Recipe Inspector, Favorite / Save Copy / Folder / Delete actions, PNG Metadata Inspector.
  4. `Models` (`tab_models.py`) — Frosted UI UX Pro Max Model Catalog cards with blue tag pills & emerald downloaded badges, Inspect, Verify SHA-256, Explicit Confirmation Download, Delete, Import `.safetensors`.
  5. `Scratch` (`tab_scratch.py`) — Scratch DDPM config (`tiny`/`small`, `cosine`/`linear`), Start/Stop/Refresh, Live Monitor (EMA samples, loss curve, console log), Checkpoints & DDIM Sampler.
  6. `LoRA` (`tab_lora.py`) — LoRA Studio (`384`/`512`, rank `4–16`, steps, LR, grad accum), Training Monitor, Trained & Imported Adapters table.
  7. `Settings` (`tab_settings.py`) — Centered Hardware & VRAM telemetry cards, Refresh Telemetry, Unload VRAM, Memory Profile selector (`auto`, `balanced`, `low_vram`, `minimal`, `cpu`), Studio Defaults (`config.yaml`).

---

## 7. Known Limitations & Honest Disclaimers

1. **No ChatGPT inside PixelForge AI:** ChatGPT is demonstrated separately as a cloud text-generation example to fulfill the assignment topic; PixelForge AI is strictly a local image-generation & diffusion training studio.
2. **4 GB VRAM ceiling:** SDXL, SD 3.x, FLUX, and full-UNet DreamBooth exceed hardware capacity and are excluded.
3. **Driver 472.19 constraint:** PyTorch stays on `2.7.1+cu118` unless the Windows NVIDIA driver is upgraded.
4. **Educational DDPM scope:** `shapes_demo` generates 32×32 geometric shapes to demonstrate diffusion math — it is NOT a photorealistic general image generator.
5. **LoRA optimizer resume:** From-scratch DDPM supports full mid-run optimizer/EMA resume; LoRA exports `.safetensors` checkpoints cleanly on stop/interval, but does not yet resume AdamW optimizer state mid-run.
