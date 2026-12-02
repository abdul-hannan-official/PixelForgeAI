# PixelForge AI — Live Presentation & Demo Checklist

_Target hardware: Windows 10 laptop, NVIDIA GTX 1050 (4 GB VRAM), Intel Core i7-7700HQ, 16 GB RAM._
_Target total demo duration inside the 25–30 min presentation: **~4–5 minutes** (handled primarily by Member 5)._

---

## 1. Pre-Presentation Setup (15 Minutes Before Class)

- [ ] **Plug in the laptop charger!** Laptop GPUs throttle heavily on battery, doubling generation time.
- [ ] **Close heavy background apps** (Chrome tabs with video, games, extra IDE windows) so Windows leaves ~3.3+ GB VRAM and ~8+ GB RAM free.
- [ ] **Verify environment once (optional, 5 seconds):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\check_env.py
  ```
  Confirm `ALL CHECKS PASSED` and `NVIDIA GeForce GTX 1050` detected.
- [ ] **Launch PixelForge AI before your turn starts:**
  Double-click **`run.bat`** (or run `.\.venv\Scripts\python.exe app.py`).
  Open **http://127.0.0.1:7860** in a clean full-screen browser window (`F11`, `100%` zoom).
- [ ] **Warm up SD 1.5 once backstage (strongly recommended!):**
  Run one quick 4-step Fast Mode draft before presenting so SD 1.5 is already loaded in memory (`0 s` load wait instead of `8.5 s` during class).
- [ ] **Keep backup outputs ready:**
  Keep `D:\PixelForgeData\outputs\2026-11-30\` and `D:\PixelForgeData\outputs\benchmark_phase4\2026-11-30\` ready in case of a thermal or projector hiccup.
- [ ] **ChatGPT demo tab (if classroom Wi-Fi is available):**
  Have ChatGPT open in a separate browser tab with the prepared prompt — OR present Slide 20 directly if classroom Wi-Fi is offline. *(PixelForge AI itself requires **zero internet**!)*

---

## 2. Step-by-Step Live Demo Script (4–5 Minutes)

### Step A — ChatGPT Text-Generation Demo (45 seconds, Slide 20)
1. Switch briefly to ChatGPT (or walk through Slide 20 if offline).
2. Prompt: `"Explain how diffusion models create images in 3 simple bullet points for a university student."`
3. **Point out:** ChatGPT predicts text tokens sequentially on cloud servers — **it is a text-generation LLM and is NOT part of PixelForge AI.**

### Step B — PixelForge AI Dashboard & Dual-Mode Glassmorphism Proof (30 seconds)
1. Switch to **http://127.0.0.1:7860** → **Dashboard** tab.
2. **Point out:**
   - Floating macOS toolbar: **`Local`**, **`GTX 1050 · 3.3/4 GB`**, **`low_vram`**, and click **`Light` / `Dark`** once to demonstrate the live Dual-Mode Glassmorphism theme toggle.
   - 4 centered glass KPI cards (`GPU Compute`, `Active Model: sd15`, `Saved PNGs: 16`, `Free Storage: 95.5 GB`).
   - 4×2 `Recent Creations` gallery showing locally saved PNGs.
3. Click **`Fast Draft`** under Quick Launch → automatically opens **Generate** with **Fast Mode (LCM)** checked, **Steps = 6**, **CFG = 1.5**.

### Step C — Live Local Text-to-Image Generation (45 seconds)
1. In **Generate**, confirm:
   - Mode: `Text to Image`
   - Base Model: `Stable Diffusion 1.5 (fp16)`
   - **Fast Mode (LCM)**: Checked (`6 steps`, `CFG 1.5`)
   - **Tiny VAE (TAESD)**: Checked (for fastest ~14 s classroom render!)
   - Dimensions: `512 × 512`, Batch: `1`
2. Click starter chip **`Cyberpunk`** or **`Cabin`** (or type a custom audience prompt).
3. Click **`Generate`**.
4. **While the progress bar moves (~14–16 seconds):** explain that every denoising step runs locally on the laptop's GTX 1050 GPU with zero internet and zero paid APIs — peak VRAM stays around **2.21 GB** out of 4 GB.
5. **When finished:** point out the status bar (`~14–16s · Peak VRAM 2.21 GB · low_vram · Seed`).

### Step D — History & Embedded PNG Recipe Proof (30 seconds)
1. Click the **History** tab and click **`Refresh`**.
2. Click the newly generated thumbnail → show the **Recipe Inspector** displaying exact Prompt, Negative Prompt, Seed, Sampler, Steps, CFG, and local file actions (`Favorite`, `Save Copy`, `Folder`, `Delete`).
3. Mention the **PNG Metadata Inspector** accordion (every PNG embeds its own JSON recipe).

### Step E — Models, Scratch, LoRA & Settings Quick Tour (60 seconds)
1. Click **Models** → point out the frosted catalog cards with blue tag pills and green verified size badges (`sd15 1.99 GiB`, `lcm_lora_sd15 0.13 GiB`, `taesd 0.01 GiB`), plus the unchecked confirmation checkbox and `Verify SHA-256` button.
2. Click **Scratch** → scroll briefly to **Checkpoints & DDIM Sampler** showing `shapes_demo (step 800)`.
3. Click **LoRA** → scroll briefly to **Trained & Imported Adapters** showing `Mercedes.safetensors (1.56 MB)`.
4. Click **Settings** → show the 4 live hardware telemetry cards (`Device`, `Free VRAM`, `Active Pipeline`, `Free Storage`), `Unload VRAM`, and `Memory Profile`.

---

## 3. Do NOT Attempt Live During Class (Use Verified Slides/Screenshots Instead)

| Action | Why NOT Live in Class | What to Show Instead |
|---|---|---|
| Full 25-step SD 1.5 generation | Takes ~40–48 s (feels slow on stage) | Use **Fast Mode LCM + TAESD (6 steps, ~14 s)** live; show 20-step benchmark comparison on Slide 12 |
| Downloading a 2 GB model | Requires internet + several minutes | Show **Models** tab cards & SHA-256 verification status |
| Live Scratch or LoRA training | Takes minutes & unloads SD 1.5 | Show real `step_0000300.png`, `step_0000800.png`, `loss.png`, and `Mercedes.safetensors` results on Slides 16 & 17 |
| 768×768 or Batch Size 4 | Slow on 4 GB VRAM | Stick to `512×512`, Batch `1` |

---

## 4. Emergency Fallback Plan

- **If Gradio doesn't open on port 7860:** run `.\.venv\Scripts\python.exe app.py --port 7861` and open `http://127.0.0.1:7861`.
- **If an image takes too long or OOM occurs:** PixelForge automatically recovers (`low_vram → minimal`). Show the pre-saved outputs in **History** and the Slide 21 verified showcase while explaining the architecture.
- **If classroom Wi-Fi is down:** PixelForge works **100% offline**; use Slide 20 for the ChatGPT text-generation comparison.
