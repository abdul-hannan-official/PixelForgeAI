# PixelForge AI — Complete Codebase Inventory & Technical Reference

_Verified directly against the live source code, virtual environment (`.venv`), test suite (`tests/`), and local data directory (`D:\PixelForgeData`) on 2026-11-30. Zero source files were modified._

---

## 1. Repository & Runtime Overview

| Property | Verified Value |
|---|---|
| **Project Name** | PixelForge AI (`v0.1.0`) |
| **Primary Language** | Python `3.12.10` (`.venv`) |
| **UI Framework** | Gradio `6.32.0` (`Blocks`, 7 Studio Workspaces, UI/UX Pro Max `MASTER.md` theme) |
| **AI / Deep Learning Core** | PyTorch `2.7.1+cu118`, Diffusers `0.43.0`, Transformers `5.24.1`, Accelerate `1.16.0`, PEFT `0.22.0`, Safetensors `0.8.0` |
| **Target Hardware** | Windows 10 · Intel Core i7-7700HQ (4C/8T) · 16 GB RAM · NVIDIA GeForce GTX 1050 (4 GB VRAM, Pascal `sm_61`, Driver `472.19`) |
| **Data Storage Root** | `D:\PixelForgeData` (outside Git repository; configurable via `config.yaml` or `PIXELFORGE_DATA`) |
| **Automated Test Suite** | `pytest 9.2.0` — **20 / 20 passing** (`tests/test_core.py`, `test_models.py`, `test_scratch.py`, `test_ui_and_lora.py`) |
| **External Paid APIs** | **None (0)** — verified offline with `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1` |

---

## 2. Complete Source File Inventory

### A. Root Entry Points, Config, Launchers & Reports

| File Path | Lines | Role & Key Responsibilities |
|---|---:|---|
| `app.py` | 29 | Main CLI & desktop entry point. Imports `pixelforge.config` first (to redirect HF caches), parses `--host`, `--port`, `--no-browser`, and calls `launch_app()`. |
| `requirements.txt` | 22 | Pinned reproducible dependency manifest with `--extra-index-url https://download.pytorch.org/whl/cu118` for GTX 1050 / Driver `472.19`. |
| `config.example.yaml` | 23 | Template configuration (`data_dir`, `memory_profile`, `default_model`, `default_width/height/steps/guidance/sampler`, `server_port`, `open_browser`). |
| `setup.bat` | 49 | One-click Windows setup script: creates `.venv` via `py -3.12 -m venv`, installs `requirements.txt`, and executes `scripts/check_env.py`. |
| `run.bat` | 18 | One-click Windows launcher: verifies `.venv` exists and runs `.venv\Scripts\python.exe app.py %*`. |
| `.gitignore` | — | Excludes `.venv/`, `__pycache__/`, `config.yaml`, `data/`, model weights, and generated images from Git. |
| `README.md` | 73 | Project overview, quickstart instructions, and hardware compatibility summary. |
| `PROJECT_PLAN.md` | 186 | Master 9-phase development plan and completion log. |
| `HARDWARE_REPORT.md` | 128 | Audited GTX 1050 hardware profile and verified GPU benchmarks. |
| `FINAL_AUDIT_REPORT.md` | 90 | Independent Phase 1–9 audit report, offline proof, 4 fixed defects, and verified limitations. |
| `UI_REDESIGN_REPORT.md` | 58 | Phase 1 dark studio UI redesign report. |
| `SKILL_BASED_UI_REDESIGN_REPORT.md` | 76 | UI/UX Pro Max skill-driven studio redesign verification report. |
| `design-system/pixelforge-ai/MASTER.md` | 233 | Canonical UI/UX Pro Max design system tokens (Deep Slate, Violet, Cyan, WCAG contrast, SVG icon spec). |
| `docs/USER_GUIDE.md` | 78 | End-user studio manual covering all tabs and workflows. |
| `docs/scratch_training.md` | 75 | Technical walkthrough of the pure-PyTorch from-scratch DDPM module. |

### B. Core Package (`pixelforge/`)

| File Path | Lines | Key Classes / Functions / Constants | Role |
|---|---:|---|---|
| `pixelforge/__init__.py` | 3 | `__version__ = "0.1.0"` | Package marker and single source of version string. |
| `pixelforge/config.py` | 95 | `Settings`, `Paths`, `SETTINGS`, `PATHS`, `PROJECT_ROOT`, `CONFIG_FILE`, `_default_data_dir()` | Loads/saves `config.yaml`, resolves `PIXELFORGE_DATA` priority, ensures `D:\PixelForgeData` subdirectories exist, and redirects `HF_HOME` / `HF_HUB_CACHE` before Diffusers imports. |
| `pixelforge/device.py` | 84 | `DeviceInfo`, `PROFILES`, `PROFILE_HELP`, `get_device_info()`, `auto_profile()`, `resolve_profile()`, `next_lower_profile()`, `free_memory()` | CUDA GPU telemetry, VRAM-based profile selection (`balanced` / `low_vram` / `minimal` / `cpu`), OOM step-down order, and `gc.collect()` + `torch.cuda.empty_cache()` cleanup. |
| `pixelforge/history.py` | 175 | `HistoryItem`, `History`, `_SCHEMA`, `a1111_parameters()`, `read_png_params()` | Saves generated PNGs into `outputs/YYYY-MM-DD/` with embedded `parameters` (A1111) + `pixelforge` (JSON) PNG text chunks, manages thread-safe SQLite index (`history.db`), search, favorites, and safe deletion scoped inside `outputs/`. |

### C. Image-Generation Engine (`pixelforge/engine/`)

| File Path | Lines | Key Classes / Functions / Constants | Role |
|---|---:|---|---|
| `pixelforge/engine/schedulers.py` | 31 | `SAMPLERS`, `SAMPLER_NAMES`, `make_scheduler()` | Registry of 8 Diffusers schedulers (`DPM++ 2M Karras`, `DPM++ 2M`, `Euler a`, `Euler`, `UniPC`, `DDIM`, `PNDM`, `LCM`) instantiated via `cls.from_config()`. |
| `pixelforge/engine/memory.py` | 101 | `detach_hooks()`, `move_to_cpu()`, `_install_strict_vae_offload()`, `apply_profile()`, `execution_device()` | 4 GB VRAM memory engine: attention slicing, VAE slicing/tiling, Accelerate model/sequential CPU offload, and custom PyTorch `unet.register_forward_pre_hook` to force VAE offload before UNet runs in Img2Img/Inpaint. |
| `pixelforge/engine/generator.py` | 335 | `GenerationRequest`, `GenerationResult`, `Cancelled`, `Generator`, `MAX_SEED`, `MODES`, `snap8()` | Thread-safe (`RLock`) local inference engine supporting `txt2img`, `img2img`, `inpaint`, fp16 `from_pipe()` weight sharing, PEFT LoRA & LCM-LoRA syncing, TAESD Tiny VAE swapping, step progress callbacks, cancellation (`threading.Event`), black-image detection, and automatic CUDA OOM profile step-down retry. |

### D. Model Catalog & Manager (`pixelforge/models/`)

| File Path | Lines | Key Classes / Functions / Constants | Role |
|---|---:|---|---|
| `pixelforge/models/catalog.py` | 187 | `CatalogEntry`, `CATALOG`, `_SD15_FP16`, `_SD15_FULL`, `_SD21_FP16`, `get()`, `by_kind()` | Curated 6-model 4 GB-safe catalog (`sd15`, `lcm_lora_sd15`, `taesd`, `sd15_inpaint`, `bk_sdm_small`, `sd_turbo`) with exact `allow_patterns`, verified byte sizes, and license metadata. Excludes SDXL/SD3.x/FLUX. |
| `pixelforge/models/manager.py` | 489 | `LocalModel`, `RemoteFileInfo`, `RemoteModelInfo`, `IntegrityReport`, `is_downloaded()`, `local_path()`, `list_incomplete()`, `inspect_remote()`, `_make_progress_tqdm()`, `download()`, `verify_integrity()`, `delete()`, `disk_usage_gb()`, `import_checkpoint()`, `import_lora()`, `list_base_models()`, `list_loras()` | Explicit-confirmation (`confirm=True`) resumable HF downloader (`force_download=False`), disk headroom guard (+1 GB), live progress tqdm relay, `.pixelforge_manifest.json` writer, `safetensors.safe_open` + SHA-256 verification, safe local `.safetensors` import, and scoped cache deletion. |

### E. From-Scratch DDPM Training (`pixelforge/training/scratch/`)

| File Path | Lines | Key Classes / Functions / Constants | Role |
|---|---:|---|---|
| `pixelforge/training/scratch/__init__.py` | 23 | Public re-exports | Exposes `UNet`, `PRESETS`, `NoiseSchedule`, `ImageFolderDataset`, `ScratchTrainer`, `TrainConfig`, `load_for_inference`, `sample`, `make_grid`, etc. |
| `pixelforge/training/scratch/unet.py` | 320 | `timestep_embedding()`, `norm_layer()`, `ResBlock`, `AttentionBlock`, `Downsample`, `Upsample`, `UNet`, `PRESETS` (`tiny` 3.65M, `small` ~25M), `build_unet()`, `count_parameters()` | Pure-PyTorch diffusion UNet with GroupNorm + SiLU ResBlocks, zero-initialized residual projections, fused SDPA multi-head self-attention, skip connections, sinusoidal timestep MLP, and class + null-class embedding for CFG. |
| `pixelforge/training/scratch/schedule.py` | 211 | `make_betas()`, `_extract()`, `NoiseSchedule` (`q_sample()`, `predict_x0_from_eps()`, `model_eps()`, `ddpm_sample()`, `ddim_sample()`, `sample()`) | Pure-PyTorch linear & cosine beta schedules (float64 precision), 1-jump forward noising, batched 2× CFG prediction, 1,000-step DDPM ancestral sampler, and 50-step DDIM fast sampler. |
| `pixelforge/training/scratch/dataset.py` | 172 | `IMG_EXTS`, `load_and_resize()`, `pil_to_tensor()`, `tensor_to_pil()`, `ImageFolderDataset`, `SHAPE_CLASSES`, `_draw_shape()`, `make_synthetic_shapes()` | Recursive image-folder dataset with subfolder class labels, bicubic short-side resize + center-crop, `[-1, 1]` normalization, automatic uint8 RAM caching (<2 GB), horizontal flip augmentation, and 4× supersampled procedural shapes generator. |
| `pixelforge/training/scratch/trainer.py` | 545 | `TrainConfig`, `ScratchTrainer`, `list_checkpoints()`, `latest_checkpoint()`, `list_runs()`, `make_grid()`, `plot_loss()`, `load_for_inference()`, `sample()` | Complete DDPM training loop: fp16 AMP + `GradScaler`, AdamW + linear LR warmup, gradient clipping, CFG label dropout (`cond_drop_prob=0.1`), EMA (`0.999` with warmup decay), Pillow loss curve plotting (no matplotlib), atomic `.tmp -> .pt` checkpoints with full resume, and thread-safe `request_stop()`. |
| `pixelforge/training/scratch/__main__.py` | 75 | `main()` | CLI entry point (`python -m pixelforge.training.scratch`) supporting both training and standalone `--sample CKPT` generation. |

### F. LoRA Fine-Tuning (`pixelforge/training/lora/`)

| File Path | Lines | Key Classes / Functions / Constants | Role |
|---|---:|---|---|
| `pixelforge/training/lora/__init__.py` | 4 | Public re-exports | Exposes `LoRAConfig` and `LoRATrainer`. |
| `pixelforge/training/lora/trainer.py` | 334 | `LoRAConfig`, `LoRATrainer`, `_discover_pairs()`, `_pil_to_sd_tensor()` | 3-stage 4 GB VRAM SD 1.5 LoRA trainer: (1) precompute & cache VAE latents then unload VAE, (2) precompute & cache CLIP embeddings then unload CLIP, (3) train fp32 PEFT rank-4..16 LoRA (`to_q`, `to_k`, `to_v`, `to_out.0`) on frozen fp16 UNet with gradient checkpointing, gradient accumulation, min-SNR (`gamma=5.0`) loss, and fp16 diffusers-compatible `.safetensors` export. |
| `pixelforge/training/lora/__main__.py` | 46 | `main()` | CLI entry point (`python -m pixelforge.training.lora --data ...`). |

### G. Gradio Desktop Studio UI (`pixelforge/ui/`)

| File Path | Lines | Key Classes / Functions | Role |
|---|---:|---|---|
| `pixelforge/ui/state.py` | 57 | `BackgroundJob`, `AppState` (`ensure_gpu_free_for_training()`, `any_training_running()`) | Shared runtime coordinator ensuring only one heavy GPU task (inference, scratch training, or LoRA training) runs on the 4 GB GPU at a time. |
| `pixelforge/ui/theme.py` | 917 | `SVG_LOGO`, `_ICON_PATHS`, `svg_icon()`, `section_header()`, `empty_state()`, `status_callout()`, `build_studio_theme()`, `FORCE_DARK_JS`, `STUDIO_CSS` | UI/UX Pro Max (`MASTER.md`) dark theme, 17 inline 1.75px SVG vector icons (zero emojis), WCAG 2.2 focus/contrast rules, reduced-motion CSS, and Gradio 6 tab icon data-URI injection. |
| `pixelforge/ui/main.py` | 176 | `_topbar_html()`, `create_app()`, `launch_app()` | Assembles the top brand/telemetry bar, all 7 studio tabs, Dashboard quick-launch cross-tab routing, and `demo.load()` initial state population. |
| `pixelforge/ui/tab_dashboard.py` | 182 | `render_dashboard_kpis()`, `recent_gallery_items()`, `build_dashboard_tab()` | Welcome hero, 4 live KPI cards (GPU/VRAM, Active Model, Gallery count, Disk free), 6 Quick Launch preset buttons, and Recent Creations 4-column gallery. |
| `pixelforge/ui/tab_generate.py` | 383 | `ASPECT_PRESETS`, `STARTER_PROMPTS`, `_model_choices()`, `_lora_choices()`, `_extract_inpaint_pair()`, `build_generate_tab()` | Full T2I / Img2Img / Inpainting studio with brush-layer alpha mask extractor, starter chips, LoRA & LCM-LoRA/TAESD toggles, live step progress bar, cancel button, and Send-to-Img2Img / Send-to-Inpaint chaining. |
| `pixelforge/ui/tab_history.py` | 151 | `build_history_tab()` | Searchable & favorite-filterable SQLite gallery, Selected Image Inspector, Save Copy (`DownloadButton`), Open Folder (`os.startfile`), safe Delete, and drop-in PNG Metadata Inspector (`read_png_params`). |
| `pixelforge/ui/tab_models.py` | 212 | `_catalog_cards_html()`, `build_models_tab()` | 6 Swiss-style catalog cards, Remote HF Metadata inspection, Explicit Download confirmation checkbox + progress bar, live SHA-256 verification, cache deletion, and local `.safetensors` checkpoint/LoRA import. |
| `pixelforge/ui/tab_scratch.py` | 254 | `_run_choices()`, `_runs_table()`, `build_scratch_tab()` | Background-thread Scratch DDPM trainer UI (`threading.Thread` daemon), Stop & Save, manual Refresh poller for EMA sample grids / loss curve / logs, saved runs table, and interactive DDIM checkpoint sampler. |
| `pixelforge/ui/tab_lora.py` | 213 | `_lora_table()`, `build_lora_tab()` | Background-thread SD 1.5 LoRA trainer UI, Stop & Export, manual Refresh poller for min-SNR loss curve / logs, and exported LoRA inventory table. |
| `pixelforge/ui/tab_settings.py` | 145 | `_hardware_cards_html()`, `build_settings_tab()` | Live CUDA/VRAM/disk telemetry cards, one-click `Unload Model & Free VRAM`, Memory Profile selector (`auto`/`balanced`/`low_vram`/`minimal`/`cpu`), and `config.yaml` defaults editor. |

### H. Utility Scripts (`scripts/`) & Automated Tests (`tests/`)

| File Path | Lines | Purpose |
|---|---:|---|
| `scripts/check_env.py` | 61 | Self-diagnostic verifying Python version, PyTorch, CUDA runtime, `sm_61` arch support, fp16 CUDA matmul, all core libraries, optional `bitsandbytes`, and free disk space. |
| `scripts/download_model.py` | 81 | CLI wrapper for `pixelforge.models.manager` supporting `--list`, `--inspect`, `--verify --hashes`, and explicit `--yes` / interactive `[y/N]` downloads. |
| `scripts/benchmark.py` | 183 | Phase 4 live GTX 1050 GPU verification suite testing all 6 generation modes (T2I, LCM, LCM+TAESD, Img2Img, Inpaint, Balanced), saving PNGs and `benchmark_summary.json`. |
| `tests/test_core.py` | 177 | 7 tests: config/paths, device profiles, catalog download guard, `.safetensors` import validation, SQLite+PNG history roundtrip, `snap8`/schedulers, and mocked CUDA OOM step-down (`balanced -> low_vram -> minimal`). |
| `tests/test_models.py` | 201 | 5 tests: default `D:\PixelForgeData\models` path, catalog integrity (no `.ckpt`/`.bin`), confirm & disk guards, mocked resumable download + `_RelayTqdm` + SHA-256 verification, and corruption/tampering/missing-file detection. |
| `tests/test_scratch.py` | 126 | 5 tests (incl. parametrized linear/cosine): UNet `tiny`/`small` shapes & null class, noise schedule math & `predict_x0_from_eps` inversion, synthetic dataset generation, and end-to-end CPU train -> resume -> inference sampling. |
| `tests/test_ui_and_lora.py` | 81 | 3 tests: Inpaint RGBA brush mask extraction, full Gradio `create_app()` build + zero-emoji UI/UX Pro Max check + accessibility assertions, and LoRA `.txt` sidecar vs fallback caption discovery. |

---

## 3. Verified Python Libraries Inventory

### Direct Dependencies (`requirements.txt`)

| Library | Pinned Version | Direct Import in Our `.py`? | Purpose in PixelForge AI |
|---|---|---|---|
| `torch` | `2.7.1+cu118` | Yes (13 files) | Core tensors, CUDA GPU compute, neural network layers, fp16 AMP, `GradScaler`, `AdamW`, `DataLoader`, checkpoints. |
| `torchvision` | `0.22.1+cu118` | No (runtime ecosystem companion) | Paired CUDA 11.8 vision companion installed alongside `torch==2.7.1+cu118`; our own image preprocessing uses Pillow + NumPy directly. |
| `diffusers` | `0.43.0` | Yes (`generator.py`, `schedulers.py`, `lora/trainer.py`) | SD 1.5 T2I/Img2Img/Inpaint pipelines, `AutoencoderKL`, `AutoencoderTiny` (TAESD), `UNet2DConditionModel`, 8 schedulers, LoRA weight saving/loading. |
| `transformers` | `5.24.1` | Yes (`lora/trainer.py`) + used by `diffusers` | `CLIPTokenizer` and `CLIPTextModel` for converting text prompts/captions into `77×768` semantic embeddings. |
| `accelerate` | `1.16.0` | No (runtime hook backend for `diffusers`) | Powers `pipe.enable_model_cpu_offload()` and `pipe.enable_sequential_cpu_offload()` hooks inside `memory.py`. |
| `peft` | `0.22.0` | Yes (`lora/trainer.py`) + used by `diffusers` | `LoraConfig` and `get_peft_model_state_dict` for rank-4 LoRA training and runtime adapter loading (LCM-LoRA & custom LoRAs). |
| `safetensors` | `0.8.0` | Yes (`manager.py`, `test_models.py`) + used by `diffusers` | Safe, zero-pickle binary weight format; `safe_open()` validates tensor headers during integrity checks. |
| `huggingface_hub` | `2.5.0` | Yes (`manager.py`, `test_models.py`) | `HfApi` metadata inspection, resumable `snapshot_download()`, and `hf_tqdm` subclass for live UI download progress. |
| `gradio` | `6.32.0` | Yes (all 9 UI files) | Local desktop studio web UI (`Blocks`, `Tabs`, `ImageEditor`, `Gallery`, `Progress`, `DownloadButton`, custom theme). |
| `pillow` (`PIL`) | `13.0.0` | Yes (10 files) | Image open/save/resize/crop, `PngInfo` metadata embedding, synthetic shape drawing (`ImageDraw`), sample grids, and loss curve plotting (no matplotlib needed!). |
| `numpy` | `2.5.4` | Yes (`dataset.py`, `lora/trainer.py`, `tab_generate.py`, tests) | Fast PIL-to-tensor conversion, RGBA brush mask alpha thresholding, and uint8 image stack caching. |
| `PyYAML` (`yaml`) | `6.0.4` | Yes (`config.py`) | Safe reading/writing of user settings in `config.yaml` (`yaml.safe_load`, `yaml.safe_dump`). |
| `pytest` | `9.2.0` | Yes (test suite) | Automated unit & integration testing (20/20 passing, `monkeypatch`, `tmp_path`, `parametrize`). |

### Key Transitive Dependencies (Installed Indirectly)

- **Web Server Stack (via `gradio`):** `fastapi==0.165.0`, `uvicorn==0.55.0`, `starlette==1.10.0`, `pydantic==2.14.4`, `httpx==0.29.0`, `jinja2==3.1.6`.
- **NLP / Hub Stack (via `transformers` / `huggingface_hub`):** `tokenizers==0.23.3`, `regex==2026.11.25`, `tqdm==4.70.1`, `filelock==3.20.x`, `fsspec==2026.9.0`, `requests==2.34.2`, `urllib3==2.8.0`.
- **System / Math / Test Internals:** `psutil==7.2.2`, `packaging==26.4`, `sympy==1.14.0`, `networkx==3.7`, `pluggy==1.7.0`.
- **Not Installed (Verified Absent):** `matplotlib`, `scipy`, `einops`, `bitsandbytes`.

---

## 4. Verified Datasets & Local Artifacts Inventory

| Dataset / Artifact | Category | Verified Location | Verified Count & Format | Resolution & Preprocessing | Used By |
|---|---|---|---|---|---|
| `synthetic_shapes_32px` | Synthetic (procedurally generated by `make_synthetic_shapes`) | `D:\PixelForgeData\datasets\synthetic_shapes_32px\{circle,square,triangle}\` | **600 PNGs** (200 per class, `0.34 MB`) | Native `32×32` RGB (drawn at `128×128`, downscaled via `LANCZOS`); cached in uint8 RAM, normalized to `[-1, 1]`, random horizontal flip. | Scratch DDPM (`shapes_demo`, `shapes_tiny`) |
| Local Mercedes Car Dataset | User-provided local folder (external source/license not recorded in project metadata) | User local folder referenced in `checkpoints/lora/Mercedes/config.json` | **26 JPGs**, **0 `.txt` sidecars** (uses fallback prompt `"mercedes"`) | Raw `228–345 px` (W) × `146–221 px` (H); resized & center-cropped via `load_and_resize()` to `512×512` RGB, normalized to `[-1, 1]`, encoded to VAE latents (`4×64×64`). | LoRA Fine-Tuning (`Mercedes.safetensors`, 39 steps, `1.56 MB`) |
| Custom Local Folders (Supported) | User-provided | Any local path passed to Train from Scratch or LoRA tab | Any supported image extension (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.gif`, `.tif`, `.tiff`) | Scratch: bicubic short-side resize + center-crop to `32×32` or `64×64`; LoRA: `384×384` or `512×512` + optional `.txt` sidecar captions. | Scratch DDPM or LoRA Trainer |
