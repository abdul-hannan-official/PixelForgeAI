# PixelForge AI — User Guide

Welcome to **PixelForge AI**, a local AI image-generation studio designed for
4 GB VRAM NVIDIA GPUs (such as your **GTX 1050**) on Windows.

---

## 1. Launching the App

- Double-click **`run.bat`** in the project folder, or run:
  ```powershell
  .\.venv\Scripts\python.exe app.py
  ```
- Optional flags: `--port 7860`, `--no-browser`.
- Close the terminal window (or press `Ctrl+C`) when you are done to stop the local server.

---

## 2. Tab-by-Tab Walkthrough

### 🏠 Dashboard
- Your landing studio overview in obsidian dark mode with violet/indigo accents.
- Live **GPU & VRAM**, **Active Model**, **Studio Gallery**, and **Data Storage** telemetry cards.
- **Quick Launch Actions** jump straight into **Generate** (preconfigured for Fast Draft 6-step LCM, High-Quality 512², Image-to-Image, or Inpaint), **Models**, **Train from Scratch**, or **LoRA Fine-Tuning**.
- **Recent Creations** displays your latest generated PNGs immediately on launch.

### ✨ Generate
- **Text to Image:** Enter a **Prompt** (and optional **Negative Prompt**), pick a resolution (default `512×512`), and click **✨ Generate**.
- **Fast Mode (LCM-LoRA):** Check **Fast Mode** for 4–8 step generations (~14–16 s on GTX 1050 instead of ~48 s). CFG automatically lowers to `1.5`.
- **Tiny VAE (TAESD):** Check for slightly faster image decoding (useful for quick drafts; uncheck for final renders).
- **Image to Image:** Switch Mode to **Image to Image** (or click **➡ Send to Img2Img** under any generated image), upload an image, and adjust **Denoising Strength** (`0.3` = subtle edit, `0.7` = major restyle).
- **Inpaint:** Switch Mode to **Inpaint** (or click **🖌 Send to Inpaint**), paint white over the region you want to change, describe the replacement in the prompt, and click **Generate**.
- **LoRA Adapters:** Pick any trained or imported `.safetensors` LoRA and tune **LoRA Strength** (`0.6`–`1.0`). Click **↻ Refresh** after training or importing a new LoRA.

### 🖼 History
- Every generated image is automatically saved as a PNG under `D:\PixelForgeData\outputs\YYYY-MM-DD\` with full embedded generation parameters.
- Search by prompt/model, star favorites (**★ Toggle Favorite**), download a copy (**💾 Save Copy**), open its folder in File Explorer (**📂 Open Folder**), delete unwanted outputs, or drop any PixelForge PNG into the **PNG Metadata Inspector** to recover its exact seed and settings.

### 📦 Models
- Visual **Model Cards** grid showing local status (`Downloaded` / `Partial` / `Not downloaded`), download size, disk usage, and license for all curated 4 GB-compatible models.
- Click **🔍 Inspect Remote Info** to see exact download size, files, and license before downloading.
- Check the confirmation box and click **⬇ Download / Resume Selected** to download (interrupted downloads resume automatically).
- Click **🛡 Verify Integrity (SHA-256)** to validate file sizes, JSON configs, `safetensors` headers, and SHA-256 hashes.
- Use the **Import Local `.safetensors`** accordion to safely copy your own SD 1.5 checkpoints or LoRAs into `D:\PixelForgeData`.

### 🧪 Train from Scratch
- Trains a compact PyTorch diffusion model from scratch (no pretrained weights). See `docs/scratch_training.md` for a full beginner guide.
- Try the built-in `synthetic` dataset first (`tiny` preset, `cosine` schedule, `800–2000` steps) to watch circles, squares, and triangles emerge from noise in minutes.

### 🎛 LoRA Fine-Tuning
- Fine-tune Stable Diffusion 1.5 on 5–30 images of a style or subject using cached latents/CLIP embeddings + frozen fp16 UNet + gradient checkpointing (~2.15 GB VRAM at both `384×384` and `512×512`!).
- Put images in a folder (e.g. `D:\PixelForgeData\datasets\my_style`). Optionally add a matching `.txt` caption file per image (e.g. `photo1.jpg` + `photo1.txt`); otherwise the **Default Instance Prompt** is used.
- When training finishes (or when you click **⏹ Stop & Export LoRA**), the `.safetensors` LoRA is exported to `D:\PixelForgeData\lora\trained\` and ready to use in the **Generate** tab.

### ⚙ Settings & Hardware
- View live GPU/VRAM/disk info, click **🧹 Unload Model & Free VRAM** anytime, switch memory profiles (`low_vram` safest default; `balanced` fits 512×512 at 2.72 GB VRAM and is ~15% faster), and save defaults to `config.yaml`.

---

## 3. Tips for GTX 1050 (4 GB VRAM)

- Keep resolution at **512×512** (or `512×640` / `640×512`) and **Batch Size 1–2**.
- Do not run heavy games or multiple GPU-accelerated apps while training LoRAs.
- PixelForge automatically unloads SD 1.5 before starting training, and automatically steps down its memory profile (`balanced → low_vram → minimal`) if an OOM ever occurs.
- Never install `cu12x` PyTorch builds unless you first upgrade NVIDIA driver `472.19`.

---

## 4. Offline Usage, Custom Storage Path & Known Limitations

- **100% Offline Generation:** Once models are downloaded, every inference and training path enforces `local_files_only=True`. PixelForge runs fully offline (verified with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`). Internet is used *only* when you explicitly click **Inspect Remote Info** or **Download** in the **Models** tab.
- **Custom Data Directory:** Copy `config.example.yaml` to `config.yaml` and set `data_dir`, or set the `PIXELFORGE_DATA` environment variable before launching `run.bat`.
- **Hardware Limitations (4 GB VRAM / Pascal GTX 1050):**
  - SDXL, SD 3.x, and FLUX models exceed 4 GB VRAM and 16 GB RAM and are intentionally excluded.
  - Full UNet fine-tuning / DreamBooth requires ≥ 12–16 GB VRAM; use the built-in cached-latent **LoRA Fine-Tuning** tab instead (~2.15 GB VRAM).
  - Resolutions above 768 px or batch sizes above 2 are slower and may trigger automatic step-down to the `minimal` sequential-offload profile.
  - LoRA training exports `.safetensors` checkpoints on stop/completion; resuming an interrupted LoRA run from mid-optimizer state is not yet supported (from-scratch DDPM training *does* support full optimizer/scaler/EMA resume).

