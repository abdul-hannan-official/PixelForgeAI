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

## 5. Model selection (researched for 4 GB VRAM)

| Model | Role | Download | VRAM (512²) | Licence |
|---|---|---|---|---|
| **stable-diffusion-v1-5/stable-diffusion-v1-5** (fp16 variant) | **Primary** model: T2I, I2I, LoRA base | ≈ 2.1 GB | ≈ 2.5–3.5 GB | CreativeML OpenRAIL-M |
| latent-consistency/lcm-lora-sdv1-5 | "Fast mode": 4–8 steps | ≈ 135 MB | +small | OpenRAIL++ |
| madebyollin/taesd | Fast preview/low-memory VAE decoder | ≈ 10 MB | tiny | MIT |
| nota-ai/bk-sdm-small / segmind/tiny-sd | "Lite" distilled SD 1.5 | ≈ 1–1.3 GB | ≈ 2 GB | OpenRAIL-M |
| stable-diffusion-v1-5 inpainting variant | Inpainting (Phase 8) | ≈ 2.1 GB | ≈ 3 GB | OpenRAIL-M |
| stabilityai/sd-turbo | Optional 1–4 step model | ≈ 2.6 GB | ≈ 3 GB | Non-commercial |
| SDXL, SD3, FLUX | ❌ excluded | 7–24 GB | Exceeds hardware | — |

**Why SD 1.5:** it is the largest model family that fits 4 GB comfortably, supports
img2img/inpainting, and has the biggest LoRA ecosystem. LoRA training on it is feasible with
heavy memory optimizations.

**Download policy:** no model is downloaded automatically. The Model Manager shows the size
and requires a confirm click (or `scripts/download_model.py --yes`). Only fp16 safetensors
files are fetched (no duplicate fp32/`.ckpt` files).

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
| 3 | Model catalog & manager + verified download of primary model | ⏳ Code ready, awaiting download approval | Catalog, manager & CLI (`scripts/download_model.py`) unit-tested; **no large models downloaded yet** |
| 4 | Generation backend (`pixelforge/engine/`) + GPU benchmark | ⏳ Code written, awaiting Phase 3 model | Backend written & scheduler/helper tests pass; real SD 1.5 GPU T2I/I2I benchmark pending Phase 3 download |
| 5 | Gradio GUI (`app.py`, `pixelforge/ui/`) | ⬜ Not started | App launches; generate from UI end-to-end |
| 6 | From-scratch DDPM (`pixelforge/training/scratch/`) | 🔄 Code & smoke tests done; full GPU run & docs pending | Core code + unit tests + 40-step GPU fp16 smoke test (0.29 s/step, 564 MB VRAM) passed; full learning run & `docs/scratch_training.md` remaining |
| 7 | LoRA fine-tuning (`pixelforge/training/lora/`) | ⬜ Not started | Short training run completes; LoRA loads and changes output |
| 8 | History (`pixelforge/history.py`), inpainting, model manager UI, LoRA in inference | 🔄 History backend tested; UI integration pending | `history.py` roundtrip/metadata/SQLite tested; UI & inpaint verification remaining |
| 9 | Full test suite, optimization, `run.bat`/`setup.bat`, docs | ⬜ Not started | Full `pytest` passes; fresh launch via `run.bat` |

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
