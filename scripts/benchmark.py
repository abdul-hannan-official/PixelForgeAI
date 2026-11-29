"""Phase 4 GPU verification & benchmark suite for PixelForge generation engine.

Tests real local inference on the installed GPU (GTX 1050 4 GB) across:
  1. Text-to-image (SD 1.5 fp16, 512x512, 20 steps, DPM++ 2M Karras, low_vram)
  2. Fast mode (SD 1.5 + LCM-LoRA, 512x512, 6 steps)
  3. Tiny VAE (TAESD) toggle & restoration
  4. Image-to-image (512x512, strength=0.6)
  5. Inpainting (512x512, center mask)
  6. Profile comparison (balanced vs low_vram; verifies OOM fallback if triggered)

Saves benchmark outputs to D:\\PixelForgeData\\outputs\\benchmark_phase4 (not git)
and prints a Markdown summary table for HARDWARE_REPORT.md.

Usage:
  .venv\\Scripts\\python scripts\\benchmark.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw  # noqa: E402

from pixelforge.config import PATHS  # noqa: E402
from pixelforge.device import get_device_info  # noqa: E402
from pixelforge.engine.generator import GenerationRequest, Generator  # noqa: E402
from pixelforge.history import History, read_png_params  # noqa: E402


def _non_trivial(im: Image.Image) -> bool:
    lo, hi = im.convert("L").getextrema()
    return (hi - lo) > 15


def main() -> int:
    info = get_device_info()
    print(f"Device: {info.summary}")
    out_dir = PATHS.outputs / "benchmark_phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = History(out_dir=out_dir)

    gen = Generator(profile="low_vram")
    t_load0 = time.perf_counter()
    gen.load("sd15")
    load_sec = time.perf_counter() - t_load0
    print(f"Loaded sd15 (profile={gen.profile}, dtype={gen.dtype}) in {load_sec:.2f}s")

    results = []

    # 1. Standard Text-to-Image (512x512, 20 steps, low_vram)
    req1 = GenerationRequest(
        prompt="a cozy wooden cabin in a snowy pine forest at golden sunset, oil painting",
        negative_prompt="blurry, low quality, distorted, watermark",
        mode="txt2img",
        width=512, height=512, steps=20, guidance=7.0,
        sampler="DPM++ 2M Karras", seed=42, model="sd15",
    )
    steps_seen = []
    res1 = gen.generate(req1, on_step=lambda i, n: steps_seen.append((i, n)))
    assert len(res1.images) == 1 and res1.images[0].size == (512, 512)
    assert _non_trivial(res1.images[0]), "txt2img produced blank/flat image!"
    item1 = hist.save(res1.images[0], req1.public_dict(), res1.seeds[0], res1.seconds)
    assert read_png_params(item1.path)["seed"] == 42
    results.append(("txt2img 512² (20 steps, DPM++ 2M Karras)", res1))
    print(f"[1] txt2img: {res1.seconds:.2f}s ({res1.seconds_per_step:.2f}s/step), "
          f"peak VRAM {res1.peak_vram_gb:.2f} GB, profile={res1.profile}, "
          f"steps_cb={len(steps_seen)}, warnings={res1.warnings}")

    # 2. Fast Mode (LCM-LoRA, 6 steps)
    req2 = GenerationRequest(
        prompt="a futuristic neon cyberpunk street in the rain, reflections, detailed",
        negative_prompt="blurry, low quality",
        mode="txt2img",
        width=512, height=512, steps=6, guidance=1.5,
        seed=101, model="sd15", fast_mode=True,
    )
    res2 = gen.generate(req2)
    assert _non_trivial(res2.images[0]), "LCM fast_mode produced blank/flat image!"
    hist.save(res2.images[0], req2.public_dict(), res2.seeds[0], res2.seconds)
    results.append(("txt2img 512² Fast/LCM-LoRA (6 steps)", res2))
    print(f"[2] fast_mode: {res2.seconds:.2f}s ({res2.seconds_per_step:.2f}s/step), "
          f"peak VRAM {res2.peak_vram_gb:.2f} GB, profile={res2.profile}, warnings={res2.warnings}")

    # 3. Fast Mode + Tiny VAE (TAESD)
    req3 = GenerationRequest(
        prompt="a vibrant coral reef with tropical fish, underwater photography",
        negative_prompt="blurry",
        mode="txt2img",
        width=512, height=512, steps=6, guidance=1.5,
        seed=202, model="sd15", fast_mode=True, tiny_vae=True,
    )
    res3 = gen.generate(req3)
    assert _non_trivial(res3.images[0]), "TAESD produced blank/flat image!"
    hist.save(res3.images[0], req3.public_dict(), res3.seeds[0], res3.seconds)
    results.append(("txt2img 512² Fast/LCM + TAESD (6 steps)", res3))
    print(f"[3] lcm+taesd: {res3.seconds:.2f}s ({res3.seconds_per_step:.2f}s/step), "
          f"peak VRAM {res3.peak_vram_gb:.2f} GB, profile={res3.profile}, warnings={res3.warnings}")

    # 4. Image-to-Image (restores full VAE, unloads LCM)
    req4 = GenerationRequest(
        prompt="a cozy wooden cabin in autumn with orange leaves, watercolor style",
        negative_prompt="blurry, distorted",
        mode="img2img", init_image=res1.images[0], strength=0.6,
        width=512, height=512, steps=15, guidance=7.0,
        sampler="DPM++ 2M Karras", seed=42, model="sd15",
        fast_mode=False, tiny_vae=False,
    )
    res4 = gen.generate(req4)
    assert _non_trivial(res4.images[0]), "img2img produced blank/flat image!"
    hist.save(res4.images[0], req4.public_dict(), res4.seeds[0], res4.seconds)
    results.append(("img2img 512² (15 steps, str 0.6)", res4))
    print(f"[4] img2img: {res4.seconds:.2f}s ({res4.seconds_per_step:.2f}s/step, "
          f"{res4.steps_run} effective steps), peak VRAM {res4.peak_vram_gb:.2f} GB, "
          f"profile={res4.profile}, warnings={res4.warnings}")

    # 5. Inpainting (center circle mask on res1)
    mask = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(mask).ellipse([160, 160, 352, 352], fill=255)
    req5 = GenerationRequest(
        prompt="a glowing golden lantern hanging in the snow",
        negative_prompt="blurry",
        mode="inpaint", init_image=res1.images[0], mask_image=mask, strength=0.85,
        width=512, height=512, steps=6, guidance=1.5,
        seed=77, model="sd15", fast_mode=True,
    )
    res5 = gen.generate(req5)
    assert _non_trivial(res5.images[0]), "inpaint produced blank/flat image!"
    hist.save(res5.images[0], req5.public_dict(), res5.seeds[0], res5.seconds)
    results.append(("inpaint 512² Fast/LCM (6 steps, str 0.85)", res5))
    print(f"[5] inpaint: {res5.seconds:.2f}s ({res5.seconds_per_step:.2f}s/step, "
          f"{res5.steps_run} effective steps), peak VRAM {res5.peak_vram_gb:.2f} GB, "
          f"profile={res5.profile}, warnings={res5.warnings}")

    # 6. Balanced profile test (whole model on GPU — verifies speed or OOM fallback)
    gen.set_profile("balanced")
    req6 = GenerationRequest(
        prompt="a serene mountain lake reflecting stars at night, detailed",
        negative_prompt="blurry",
        mode="txt2img",
        width=512, height=512, steps=6, guidance=1.5,
        seed=303, model="sd15", fast_mode=True,
    )
    res6 = gen.generate(req6)
    assert _non_trivial(res6.images[0]), "balanced profile produced blank/flat image!"
    hist.save(res6.images[0], req6.public_dict(), res6.seeds[0], res6.seconds)
    results.append((f"txt2img 512² Fast/LCM (req=balanced -> {res6.profile})", res6))
    print(f"[6] balanced: {res6.seconds:.2f}s ({res6.seconds_per_step:.2f}s/step), "
          f"peak VRAM {res6.peak_vram_gb:.2f} GB, profile={res6.profile}, warnings={res6.warnings}")

    gen.unload()

    summary = {
        "device": info.summary,
        "load_sec": round(load_sec, 2),
        "history_count": hist.count(),
        "runs": [
            {
                "label": lbl,
                "seconds": round(r.seconds, 2),
                "sec_per_step": round(r.seconds_per_step, 3),
                "steps_run": r.steps_run,
                "peak_vram_gb": round(r.peak_vram_gb, 2),
                "profile": r.profile,
                "warnings": r.warnings,
            }
            for lbl, r in results
        ],
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== BENCHMARK SUMMARY ===")
    for r in summary["runs"]:
        print(f"  {r['label']:<52} {r['seconds']:6.2f}s  ({r['sec_per_step']:.2f}s/step)  "
              f"VRAM {r['peak_vram_gb']:.2f} GB  [{r['profile']}]")
    print(f"\nSaved {hist.count()} benchmark images + summary to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
