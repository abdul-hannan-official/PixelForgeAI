# PixelForge AI — Project Specification & Implementation Plan

## 1. Goal

A fully local AI image-generation studio for Windows, written in Python, designed around an
**NVIDIA GTX 1050 (4 GB VRAM)**, i7-7700HQ and 16 GB RAM. No paid or remote image APIs —
all inference and training run on this machine. Internet is used only to download
open model weights **after explicit user confirmation**.

## 2. Feature scope

| # | Feature | Local status |
|---|---|---|
| 1 | Text-to-image | ✅ SD 1.5 family |
| 2 | Image-to-image | ✅ |
| 3 | Negative prompts | ✅ |
| 4 | Size, steps, CFG, seed, sampler, batch | ✅ (sizes limited to ≤ 768 px) |
| 5 | Local model loading & management | ✅ curated catalog + local `.safetensors` import |
| 6 | Educational diffusion model trained from scratch | ✅ small DDPM, 32–64 px |
| 7 | LoRA fine-tuning | ⚠️ experimental at 512², reliable at 256–384² |
| 8 | History & saving (PNG metadata) | ✅ |
| 9 | Model checkpoints (resumable training) | ✅ |
| 10 | Professional GUI | ✅ Gradio Blocks, multi-tab |
| + | Inpainting, upscale (simple), LoRA loading in inference | ✅ Phase 8 |

## 3. Architecture

```mermaid
flowchart TD
    UI["Gradio UI (ui/)"] --> SVC["Services layer"]
    SVC --> GEN["engine/generator.py<br/>T2I, I2I, Inpaint"]
    SVC --> MM["models/manager.py<br/>catalog, download, import"]
    SVC --> HIS["history.py<br/>SQLite + PNG metadata"]
    SVC --> TR["training/<br/>scratch DDPM, LoRA"]
    GEN --> OPT["engine/memory.py<br/>VRAM profiles & optimizations"]
    GEN --> DIF["Diffusers pipelines"]
    TR --> TORCH["PyTorch 2.7.1 + CUDA 11.8"]
    MM --> DATA[("Data directory<br/>models/ outputs/ datasets/ checkpoints/")]
    HIS --> DATA
```

### Directory layout

```
Local Image Gen AI LLM/            (Git repository — source only)
├─ app.py                          entry point: launches the GUI
├─ run.bat / setup.bat             one-click launch & setup for Windows
├─ requirements.txt                pinned dependencies
├─ config.example.yaml             user-editable settings template
├─ pixelforge/
│  ├─ config.py                    paths & settings (data dir is configurable)
│  ├─ device.py                    hardware detection, VRAM profile selection
│  ├─ engine/
│  │  ├─ generator.py              pipeline loading, T2I / I2I / inpaint
│  │  ├─ memory.py                 offload, slicing, tiling strategies
│  │  └─ schedulers.py             sampler registry
│  ├─ models/
│  │  ├─ catalog.py                curated lightweight model list with sizes
│  │  └─ manager.py                download (explicit confirm), import, delete
│  ├─ history.py                   SQLite history + metadata embedding
│  ├─ training/
│  │  ├─ scratch/                  tiny UNet, DDPM scheduler, trainer, sampler
│  │  └─ lora/                     LoRA trainer for SD 1.5 (peft)
│  └─ ui/                          one module per tab
├─ scripts/                        check_env.py, benchmark.py, download_model.py
├─ tests/                          pytest suite (fast CPU tests + optional GPU tests)
└─ docs/                           user guide
```

Data directory (**outside Git**, configurable, default proposed `D:\PixelForgeData`):

```
PixelForgeData/
├─ models/        Hugging Face cache + imported checkpoints
├─ lora/          trained and imported LoRA files
├─ outputs/       generated images (dated folders) + history.db
├─ datasets/      training datasets
└─ checkpoints/   from-scratch & LoRA training checkpoints
```

## 4. Dependencies (verified & pinned in `requirements.txt`)

| Package | Verified version | Reason |
|---|---|---|
| Python | 3.12.10 (`.venv`) | Supported by all libraries |
| torch / torchvision | **2.7.1+cu118 / 0.22.1+cu118** | Verified on driver 472.19 & `sm_61` |
| diffusers | 0.43.0 | SD pipelines, schedulers, LoRA loading |
| transformers | 5.24.1 | CLIP text encoder |
| accelerate | 1.16.0 | CPU offload, mixed-precision training |
| peft | 0.22.0 | LoRA adapters |
| safetensors / huggingface_hub | 0.8.0 / 2.5.0 | Safe weights, explicit downloads |
| gradio | 6.32.0 | GUI |
| Pillow / NumPy / PyYAML | 13.0.0 / 2.5.4 / 6.0.4 | Image I/O, arrays, config |
| pytest | 9.2.0 | Automated tests |
| bitsandbytes (optional) | Not installed yet | To be probed in Phase 7; standard AdamW is fallback |

All exact pins are saved in `requirements.txt` and passed `pip check`, `scripts/check_env.py`, and pipeline/UI import tests.
xFormers is intentionally excluded (no compatible wheel for torch 2.7.1+cu118 on Windows; PyTorch SDPA is used instead).

## 5. Model selection (verified on Hugging Face Hub for 4 GB VRAM)

All repositories below were verified via metadata-only Hugging Face Hub API inspection
(`scripts/download_model.py --inspect`, ungated, public, zero weights downloaded yet):

| Key | Official HF Source | Role | Exact Download (fp16) | Files | VRAM (512²) | Licence |
|---|---|---|---|---|---|---|
| **`sd15`** | `stable-diffusion-v1-5/stable-diffusion-v1-5` | **Primary** model: T2I, I2I, LoRA base | **1.99 GiB (2.13 GB)** | 13 | ≈ 2.5–3.5 GB | CreativeML OpenRAIL-M |
| **`lcm_lora_sd15`** | `latent-consistency/lcm-lora-sdv1-5` | Optional "Fast mode" (4–8 steps) | **128.4 MiB (0.135 GB)** | 1 | +small | OpenRAIL++ |
| **`taesd`** | `madebyollin/taesd` | Optional fast/low-memory VAE decoder | **9.3 MiB (0.010 GB)** | 2 | tiny | MIT |
| `sd15_inpaint` | `stable-diffusion-v1-5/stable-diffusion-inpainting` | Dedicated inpainting (Phase 8) | **1.99 GiB (2.13 GB)** | 13 | ≈ 3 GB | CreativeML OpenRAIL-M |
| `bk_sdm_small` | `nota-ai/bk-sdm-small` | Distilled SD 1.5 (ships fp32, runs fp16) | **2.57 GiB (2.76 GB)** | 13 | ≈ 2 GB | CreativeML OpenRAIL-M |
| `sd_turbo` | `stabilityai/sd-turbo` | Optional 1–4 step distilled SD 2.1 | **2.40 GiB (2.58 GB)** | 12 | ≈ 3 GB | Stability AI Non-Commercial |
| SDXL, SD3, FLUX | ❌ excluded | Too large for 4 GB VRAM / 16 GB RAM | 7–24 GB | — | Exceeds hardware | — |

**Why SD 1.5:** it is the largest open model family that fits 4 GB VRAM cleanly, supports
img2img/inpainting, and has the broadest LoRA ecosystem.

**Download & integrity policy (`pixelforge/models/manager.py`):**
- Default destination: `D:\PixelForgeData\models` (`D:\PixelForgeData\models\hf` for Hub cache, `D:\PixelForgeData\models\imported` for local `.safetensors`).
- No automatic downloads (`confirm=True` required; disk space checked with ≥ 1 GB safety headroom).
- Only required fp16 `.safetensors` + config/tokenizer files are fetched (legacy `.ckpt`/`.bin`, fp32 duplicates, and `safety_checker` are excluded).
- Supports **resumable downloads** (`force_download=False` + `.incomplete` partial blob detection), **live byte progress reporting** (headless/GUI-safe `tqdm` relay), and **integrity verification** (file completeness, JSON syntax, `safetensors` header structure, byte sizes, and SHA-256 checksums via `.pixelforge_manifest.json` / LFS blob digests).

## 6. Memory strategy (engine/memory.py)

Profiles chosen automatically from detected VRAM (overridable in Settings):

| Profile | When | Techniques |
|---|---|---|
| `low_vram` (default for 4 GB) | 3–6 GB | fp16, SDPA attention, attention slicing, VAE slicing + tiling, **model CPU offload** |
| `balanced` | measured to fit | fp16 fully on GPU, attention + VAE slicing |
| `minimal` | OOM fallback | sequential CPU offload (slow but ~1 GB VRAM) |
| `cpu` | no CUDA | fp32 on CPU |

Automatic OOM recovery: on `torch.cuda.OutOfMemoryError` the engine clears cache, steps
down one profile and retries once.

## 7. Educational from-scratch model (Phase 6)

- Compact UNet (≈ 5–35 M params) written in readable PyTorch, plus own DDPM noise schedule
  and DDPM/DDIM samplers — every step commented for learning.
- Resolution 32×32 or 64×64, unconditional or class-conditional (folder = class).
- Datasets: any folder of images the user provides; a tiny auto-generated synthetic dataset
  (shapes) for a guaranteed quick demo.
- fp16 AMP, EMA weights, resumable checkpoints, sample grids during training, loss plot.
- Expectation: shapes in minutes; recognisable 64 px images from a few hundred images in a few hours.

## 8. LoRA fine-tuning (Phase 7)

- Base: SD 1.5. Rank 4–16 on UNet attention layers (peft).
- Memory tricks: pre-compute & cache VAE latents and CLIP text embeddings (encoders unloaded
  during training), fp16 AMP, gradient checkpointing, batch size 1 + gradient accumulation,
  8-bit AdamW if bitsandbytes works, otherwise standard AdamW.
- Default 384 px; 512 px offered as experimental after a VRAM probe.
- Output: `.safetensors` LoRA usable in the Generate tab.

## 9. Milestones & current status

| Phase | Deliverable | Status | Acceptance test |
|---|---|---|---|
| 1 | Hardware audit, `HARDWARE_REPORT.md`, `PROJECT_PLAN.md` | ✅ Complete | Audited Windows, GTX 1050 (4 GB, driver 472.19), disk, RAM, Python 3.12 |
| 2 | `.venv`, pinned `requirements.txt`, `scripts/check_env.py`, Git repo | ✅ Complete | `check_env.py` ALL CHECKS PASSED; `pip check` clean; CUDA `sm_61` + fp16 verified; 11/11 unit tests pass |
| 3 | Model catalog & manager + verified download of primary model | ✅ Complete | `sd15`, `lcm_lora_sd15`, `taesd` downloaded to `D:\PixelForgeData\models\hf` (2.12 GiB) and passed full SHA-256 + `safetensors` integrity checks |
| 4 | Generation backend (`pixelforge/engine/`) + GPU benchmark | ✅ Complete | All 6 modes (T2I, LCM Fast, TAESD, I2I, Inpaint, Balanced) verified on GTX 1050 via `scripts/benchmark.py` (2.08–2.72 GB peak VRAM, 13–48 s/image, zero OOMs) |
| 5 | Gradio GUI (`app.py`, `pixelforge/ui/`) | ✅ Complete | Gradio 6.32 multi-tab UI launched (`HTTP 200`, 40 endpoints) & verified live end-to-end generation (`13.8 s`, `2.21 GB VRAM`) |
| 6 | From-scratch DDPM (`pixelforge/training/scratch/`) | ✅ Complete | 800-step GPU run (`0.215 s/step`, `563.8 MB VRAM`, loss `0.657 → 0.0208`), GPU resume verified, `docs/scratch_training.md` written |
| 7 | LoRA fine-tuning (`pixelforge/training/lora/`) | ✅ Complete | Verified on GTX 1050 at **384×384** (`2.11 GB VRAM`, `3.06 s/step`) & **512×512** (`2.15 GB VRAM`, `3.13 s/step`); exported LoRA loaded in `Generator` & changed output (`mean_abs_pixel_diff = 23.27`) |
| 8 | History (`pixelforge/history.py`), inpainting, model manager UI, LoRA in inference | ✅ Complete | All tabs wired & tested (History search/fav/delete/PNG inspector, Inpaint brush mask extractor, Model Manager explicit download + SHA-256 verify, LoRA inference) |
| 9 | Full test suite, optimization, `run.bat`/`setup.bat`, docs | ✅ Complete | 19/19 `pytest` pass, `scripts/check_env.py` pass, `run.bat`/`setup.bat`, `README.md`, `docs/USER_GUIDE.md` |

## 10. Resource expectations

| Item | Disk | Location |
|---|---|---|
| Virtual env (torch cu118 + libs) | **6.25 GB** (measured) | `C:` (project `.venv`; 21.65 GB remaining free) |
| SD 1.5 fp16 + LCM-LoRA + TAESD | ≈ 2.3 GB | `D:\PixelForgeData` (97.9 GB free) |
| Optional extra models | 1–3 GB each | `D:\PixelForgeData` |
| Outputs / datasets / checkpoints | user-dependent (100 MB – 10 GB) | `D:\PixelForgeData` |

RAM: ~5–7 GB while generating with CPU offload; close browsers/games during LoRA training.

## 11. Safety rules followed

No paid APIs · no silent large downloads · no driver/system changes without approval ·
no deletion of user files · data kept outside source tree · every feature tested before
being marked working (see `CHANGELOG.md`).
