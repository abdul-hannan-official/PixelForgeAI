# Training a Diffusion Model from Scratch (Educational Guide)

PixelForge AI includes a compact, readable PyTorch diffusion model in
`pixelforge/training/scratch/` designed to teach how diffusion models work and
to train comfortably on a **4 GB GTX 1050** with **zero external model downloads**.

---

## How Diffusion Works (Plain English)

1. **Forward process (adding noise):** Starting with a clean image `x0`, we pick a
   random step `t` between `0` and `999` and mix in Gaussian noise according to
   the noise schedule (`schedule.py`). At `t = 0` the image is almost clean; at
   `t = 999` it is pure static.
2. **Training (`trainer.py`):** We give the noisy image `x_t`, the timestep `t`,
   and (optionally) a class label `y` to a **UNet** (`unet.py`) and ask it to
   predict the exact noise that was added. The loss is simple Mean Squared Error
   (MSE) between predicted noise and true noise.
3. **Reverse process (generating):** Starting from pure random noise, we repeatedly
   ask the UNet what noise is present and subtract a little bit of it:
   - **DDPM** walks back through all 1,000 steps (slow).
   - **DDIM** takes 25–50 larger deterministic jumps (20× faster, default in PixelForge).
4. **Classifier-Free Guidance (CFG):** During training we randomly hide the class
   label 10% of the time. At generation time we run the UNet both with and without
   the label and steer the prediction toward the requested class (`guidance = 2.0`).

---

## Code Tour

| File | What it teaches |
|---|---|
| `pixelforge/training/scratch/unet.py` | Sinusoidal timestep embeddings, GroupNorm + SiLU ResBlocks, low-res self-attention, class conditioning |
| `pixelforge/training/scratch/schedule.py` | Linear & cosine beta schedules, one-step `q_sample`, DDPM & DDIM samplers, CFG |
| `pixelforge/training/scratch/dataset.py` | Recursive image-folder loader, `[-1, 1]` normalization, synthetic shapes generator |
| `pixelforge/training/scratch/trainer.py` | fp16 AMP + `GradScaler`, AdamW warmup, EMA weights, resumable checkpoints, loss plots |

---

## Running from the GUI or CLI

**In the GUI:** open the **🧪 Train from Scratch** tab, leave Dataset as `synthetic`,
click **▶ Start / Resume Training**, then sample from the saved checkpoint below.

**From the command line (PowerShell):**

```powershell
# Quick synthetic shapes demo (32x32, 3 classes: circle / square / triangle)
.\.venv\Scripts\python.exe -m pixelforge.training.scratch --data synthetic --preset tiny --steps 800 --batch-size 32 --beta-schedule cosine

# Train on your own folder of images (subfolders = classes, or add --uncond)
.\.venv\Scripts\python.exe -m pixelforge.training.scratch --data D:\PixelForgeData\datasets\my_images --preset tiny --steps 4000 --run-name my_run

# Sample a grid from any saved checkpoint
.\.venv\Scripts\python.exe -m pixelforge.training.scratch --sample D:\PixelForgeData\checkpoints\scratch\shapes_demo\ckpt_step0000800.pt --n 9 --class-label all --out samples.png
```

---

## Measured Performance on GTX 1050 (4 GB VRAM)

Verified run (`shapes_demo`, `tiny` preset — 3.65M parameters, 32×32, 600 synthetic
images, cosine schedule, batch size 32, fp16 AMP):

| Metric | Measured Result |
|---|---|
| Speed | **0.215 s/step** (~2.2 min for 600 steps) |
| Peak VRAM | **563.8 MB** (of 4,096 MB) |
| Loss progression | `0.6570` (step 100) → `0.0970` (step 200) → `0.0291` (step 600) → **`0.0208`** (step 800 after resume) |
| Checkpoint resume | Verified (`ckpt_step0000600.pt` → `ckpt_step0000800.pt`) |
| Artifacts | `D:\PixelForgeData\checkpoints\scratch\shapes_demo\` (`samples/`, `loss.png`, `ckpt_step*.pt`) |

### Recommended GTX 1050 Settings
- **`tiny` preset (32×32, 3.65M params):** batch size `32`–`64`, `2,000`–`5,000` steps (7–20 min). Great for learning and small icons/shapes/sprites.
- **`small` preset (64×64, ~25M params):** batch size `8`–`16`, `10,000`+ steps (several hours). Keep laptop plugged in and well ventilated; checkpoints save periodically so you can pause and resume anytime.
