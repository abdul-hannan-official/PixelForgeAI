# PixelForge AI — Hardware & Environment Report

_Audit date: 2026-11-29. Collected with `Get-CimInstance`, `nvidia-smi`, `py -0p`, `pip index`._

## 1. System summary

| Component | Detected value | Notes for AI workloads |
|---|---|---|
| OS | Windows 10 Home 22H2 (build 19045), 64-bit | Supported by PyTorch / Diffusers |
| CPU | Intel Core i7-7700HQ, 4 cores / 8 threads @ 2.8 GHz | OK for CPU offload & preprocessing; very slow for pure-CPU diffusion |
| RAM | 15.9 GB total, ~7.4 GB free at audit time | Enough for SD 1.5 with CPU offload; **too tight for SDXL** |
| Page file | 2.4 GB (system managed) | Small — loading large models into RAM may fail if RAM is exhausted |
| dGPU | NVIDIA GeForce GTX 1050, **4096 MiB VRAM** (4019 MiB free) | Pascal architecture, compute capability **6.1** |
| iGPU | Intel HD Graphics 630 | Drives the display, so the GTX 1050 is almost fully free for compute |
| NVIDIA driver | **472.19** (Sept 2021), WDDM | Max native CUDA = **11.4** |
| CUDA toolkit (nvcc) | Not installed | Not needed — PyTorch wheels bundle the CUDA runtime |
| `nvidia-smi` | Present at `C:\Program Files\NVIDIA Corporation\NVSMI\` but **not on PATH** | Harmless; the app queries VRAM via PyTorch |
| Python | 3.12.10 (only installation; `py` launcher present) | Supported by all chosen libraries |
| pip | 25.0.1 (system), upgraded inside venv | |
| Git | 2.56.0 | Available for version control |
| Conda | Not installed | Not needed — we use `venv` |

## 2. Disk space

| Drive | Free | Used | Recommended use |
|---|---|---|---|
| C: | 27.9 GB | 146.9 GB | Source code + virtual environment (~6 GB) |
| D: | **97.9 GB** | 149.1 GB | **Recommended for models, datasets, checkpoints, outputs** |
| E: | 11.8 GB | 41.9 GB | Not recommended |

The project lives on C: (`Downloads\Local Image Gen AI LLM`). Model storage location is configurable (see `PROJECT_PLAN.md` §5).

## 3. CUDA / PyTorch compatibility analysis

- Driver 472.19 natively supports **CUDA 11.4**.
- Through CUDA *minor-version compatibility*, any CUDA 11.x runtime runs on drivers ≥ 452.39 (Windows). Therefore **PyTorch `cu118` wheels work**.
- PyTorch `cu121`, `cu124`, `cu126`, `cu128` wheels require driver ≥ 527/528 and **will NOT work** without a driver update.
- The newest PyTorch release published for cu118 is **2.7.1** (`torchvision 0.22.1`). cu118 builds include `sm_61` kernels (needed for the GTX 1050). Newer cu128 builds dropped Pascal support entirely.
- **Decision:** `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118`. No driver change required.

> Optional future improvement (requires your approval, system-level change): updating the NVIDIA driver to a recent Pascal-supported release would allow newer PyTorch builds. **It is not required** for this project.

## 4. GPU limitations (GTX 1050, 4 GB, Pascal)

| Limitation | Impact | Mitigation |
|---|---|---|
| 4 GB VRAM | SD 1.5 fp32 (≈3.4 GB UNet alone) does not fit with activations | fp16 weights, attention slicing, VAE slicing/tiling, model CPU offload |
| Pascal has no Tensor Cores; native fp16 math is slow | fp16 saves memory but gives no speed-up | fp16 used for memory, not speed; benchmarked in Phase 4 |
| No bf16 support | bf16 training unavailable | Use fp16 mixed precision with gradient scaling |
| No FlashAttention / xFormers official wheels for this combo | Lower attention efficiency | PyTorch SDPA (memory-efficient kernel) + attention slicing |
| Display shares the system but not this GPU | Positive: nearly all 4 GB usable | — |
| Laptop thermals (7700HQ + 1050) | Throttling on long training runs | Checkpoint frequently; resumable training |

## 5. What can run locally vs. needs more GPU

| Feature | Runs on this machine? | Expected performance (estimate, to be benchmarked) |
|---|---|---|
| SD 1.5-family text-to-image, 512×512 | ✅ Yes (fp16 + optimizations) | ~1.5–3 s/step → 20 steps ≈ 30–60 s |
| SD 1.5 + LCM-LoRA (4–8 steps) | ✅ Yes | ≈ 8–20 s per image |
| Tiny/distilled SD (BK-SDM, Tiny-SD) | ✅ Yes, faster | ≈ 40–60 % of SD 1.5 time |
| Image-to-image, inpainting (SD 1.5) | ✅ Yes | Similar to text-to-image |
| 768×768 with SD 1.5 | ⚠️ Possible with VAE tiling + offload | Slow (2–3× time) |
| SD-Turbo (SD 2.1 distilled, 1–4 steps) | ✅ Yes | ≈ 5–10 s; non-commercial licence |
| SDXL / SDXL-Turbo | ⚠️ Only with sequential CPU offload | Minutes per image; RAM-limited. **Not recommended** |
| SD 3.x, FLUX, modern large DiT models | ❌ No | Need 12–24 GB VRAM |
| From-scratch DDPM 32×32 / 64×64 | ✅ Yes | Minutes–hours depending on dataset & resolution |
| LoRA fine-tuning SD 1.5 at 512² | ⚠️ Experimental (fp16 AMP, grad checkpointing, 8-bit Adam, cached latents) | ~3–6 s/step; 1000 steps ≈ 1–2 h |
| LoRA fine-tuning at 256–384² | ✅ More reliable | Faster, lower quality |
| Full fine-tuning SD 1.5 / DreamBooth (full UNet) | ❌ No | Needs ≥ 12–16 GB VRAM |
| CPU-only generation | ✅ Fallback | ~10–20 s/step (very slow) |

## 6. Live verification log

### 2026-11-29 — Phase 2 environment & GPU verification

Verified inside `.venv` (`Python 3.12.10`) using `scripts/check_env.py`, `pip check`, pipeline/UI import checks, `pytest`, and a 40-step GPU fp16 smoke test (no external model downloads):

- **PyTorch / CUDA:** `torch 2.7.1+cu118`, `torchvision 0.22.1+cu118`, CUDA runtime `11.8`, `torch.cuda.is_available() == True`.
- **GPU detected:** `NVIDIA GeForce GTX 1050`, compute capability `sm_61` (confirmed present in `torch.cuda.get_arch_list()`).
- **VRAM at idle (after CUDA init):** `3.30 GB free / 4.00 GB total` (`nvidia-smi` reports `4019 MiB / 4096 MiB` before PyTorch context init).
- **fp16 matmul sanity test:** passed (`mean=18.08`).
- **Core packages verified:** `diffusers 0.43.0`, `transformers 5.24.1`, `accelerate 1.16.0`, `peft 0.22.0`, `safetensors 0.8.0`, `huggingface_hub 2.5.0`, `gradio 6.32.0`, `Pillow 13.0.0`, `numpy 2.5.4`, `PyYAML 6.0.4`, `pytest 9.2.0`.
- **Optional `bitsandbytes`:** not installed yet (deferred to Phase 7 LoRA probing; standard AdamW remains the safe default on Pascal/Windows).
- **Dependency integrity:** `pip check` → `No broken requirements found.`
- **Disk after `.venv` install:** `C:` **21.65 GB free** (`.venv` ≈ 6.25 GB), `D:` **97.90 GB free** (`D:\PixelForgeData` initialized and empty).
- **Unit tests:** `pytest -v` → **11 passed** (18.01 s).
- **GPU fp16 AMP smoke test (`pixelforge.training.scratch`, `tiny` 3.65M UNet, 32×32, batch 32, 40 steps):**
  - Speed: **0.286 s/step**
  - Peak VRAM: **563.8 MB**
  - Checkpoint save, reload on CUDA, and DDIM sampling verified.

### 2026-11-29/30 — Phase 3 & 4 real model download & GTX 1050 GPU benchmark

Downloaded and SHA-256 + `safetensors` verified into `D:\PixelForgeData\models\hf`:
- `sd15` (`stable-diffusion-v1-5/stable-diffusion-v1-5` fp16): **2,035.3 MiB** (13 files, 3 safetensors, 3 SHA-256 verified)
- `lcm_lora_sd15` (`latent-consistency/lcm-lora-sdv1-5`): **128.4 MiB** (1 file, 1 SHA-256 verified)
- `taesd` (`madebyollin/taesd`): **9.3 MiB** (2 files, 1 SHA-256 verified)

Measured on **NVIDIA GeForce GTX 1050 (4 GB VRAM, driver 472.19, torch 2.7.1+cu118)** via `scripts/benchmark.py` (warm pipeline load: **8.48 s**; **zero OOMs**, **zero warnings**):

| Workload (512×512) | Profile | Total time | Speed | Peak VRAM |
|---|---|---:|---:|---:|
| Text-to-image (20 steps, DPM++ 2M Karras) | `low_vram` | **48.14 s** | 2.41 s/step | **2.08 GB** |
| Text-to-image Fast / LCM-LoRA (6 steps) | `low_vram` | **15.56 s** | 2.59 s/step | **2.21 GB** |
| Text-to-image Fast / LCM + TAESD (6 steps) | `low_vram` | **13.82 s** | 2.30 s/step | **2.21 GB** |
| Image-to-image (15 steps, strength 0.6 → 9 steps) | `low_vram` | **19.08 s** | 2.12 s/step | **2.08 GB** |
| Inpainting Fast / LCM (6 steps, strength 0.85 → 5 steps) | `low_vram` | **15.72 s** | 3.14 s/step | **2.21 GB** |
| Text-to-image Fast / LCM (6 steps, full GPU) | `balanced` | **13.11 s** | 2.19 s/step | **2.72 GB** |

Key engineering findings verified on hardware:
- `cls.from_pipe(self.base)` without `dtype=torch.float16` silently upcasts shared SD 1.5 weights to `float32` (3.54 GB UNet), causing OOM on 4 GB cards; passing `dtype=self.dtype` keeps all modes strictly `float16` (~2.08–2.21 GB peak VRAM).
- Adding a strict VAE pre-offload hook before UNet denoising ensures `img2img` and `inpaint` stay at 2.08–2.21 GB peak VRAM in `low_vram`.
- `balanced` mode (entire SD 1.5 fp16 pipeline resident on GPU) fits in 4 GB VRAM at 512×512 (**2.72 GB peak**) and is ~15% faster than `low_vram`; `low_vram` remains the safest default for larger sizes or simultaneous desktop usage.

### 2026-11-30 — Phase 5, 6 & 7 live GPU verification

- **Phase 5 (Gradio 6.32 UI end-to-end):** Launched locally (`HTTP 200`, 40 endpoints, zero Gradio warnings), executed live `/_run_generate` request via `gradio_client` (512×512, Fast Mode + TAESD, 4 steps) → **13.8 s**, **2.21 GB peak VRAM**, saved to `D:\PixelForgeData\outputs\2026-11-30`, closed cleanly.
- **Phase 6 (From-scratch DDPM GPU training + resume):** `shapes_demo` (`tiny` 3.65M UNet, 32×32, 600 synthetic images, cosine schedule, batch 32, fp16 AMP):
  - **0.215 s/step**, **563.8 MB peak VRAM**
  - Loss: `0.6570` (step 100) → `0.0970` (step 200) → `0.0291` (step 600) → resumed from `ckpt_step0000600.pt` → **`0.0208`** (step 800).
- **Phase 7 (SD 1.5 LoRA fine-tuning on GTX 1050, cached latents/CLIP + frozen fp16 UNet + gradient checkpointing, rank 4, 0.80M trainable params / 9.1 MB):**
  - **384×384** (`grad_accum=2`, 12 steps): **3.06 s/step**, **2,163.6 MB (2.11 GB) peak VRAM**, loss `0.0102 → 0.0051`.
  - **LoRA inference verification:** loaded trained `.safetensors` into `Generator` alongside LCM-LoRA; verified `mean_abs_pixel_diff = 23.27` vs base model (same seed & prompt).
  - **512×512** (`grad_accum=1`, 3-step probe): **3.13 s/step**, **2,199.3 MB (2.15 GB) peak VRAM** — fits comfortably in 4 GB VRAM with ~1.8 GB headroom!
- **Disk after Phase 3–7:** `C:` **21.0 GB free**, `D:` **95.77 GB free** (`sd15`: 1.99 GiB, `lcm_lora_sd15`: 0.13 GiB, `taesd`: 0.01 GiB).



