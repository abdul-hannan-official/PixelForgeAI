"""Inspect, download (explicitly), or verify catalog models.

Usage:
  .venv\\Scripts\\python scripts\\download_model.py --list
  .venv\\Scripts\\python scripts\\download_model.py --inspect sd15 lcm_lora_sd15 taesd
  .venv\\Scripts\\python scripts\\download_model.py --verify sd15 --hashes
  .venv\\Scripts\\python scripts\\download_model.py sd15 lcm_lora_sd15 taesd --yes
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pixelforge.config import PATHS  # noqa: E402
from pixelforge.models import catalog, manager  # noqa: E402

ap = argparse.ArgumentParser(description="PixelForge explicit model manager CLI")
ap.add_argument("keys", nargs="*", help="Catalog model keys (e.g. sd15 lcm_lora_sd15 taesd)")
ap.add_argument("--list", action="store_true", help="List available catalog models")
ap.add_argument("--inspect", action="store_true",
                help="Fetch remote metadata/sizes ONLY (downloads zero weights)")
ap.add_argument("--verify", action="store_true", help="Verify integrity of downloaded model(s)")
ap.add_argument("--hashes", action="store_true", help="Also verify full SHA-256 digests")
ap.add_argument("--yes", action="store_true", help="Explicitly confirm model download")
a = ap.parse_args()

if a.list or not a.keys:
    print(f"Model storage folder: {PATHS.models} (HF cache: {PATHS.hf_cache})\n")
    for e in catalog.CATALOG.values():
        if manager.is_downloaded(e.key):
            status = "downloaded"
        elif manager.list_incomplete(e.key):
            status = "partial"
        else:
            status = "-"
        print(f"{e.key:<15} {e.size_gb:>5.2f} GB  {status:<10}  {e.name}  [{e.license}]")
    sys.exit(0)

if a.inspect:
    grand_total = 0
    for k in a.keys:
        info = manager.inspect_remote(k)
        grand_total += info.total_bytes
        print(f"\n=== {info.name} ({info.key}) ===")
        print(f"  Source:      https://huggingface.co/{info.repo_id}")
        print(f"  Revision:    {info.revision[:12]}")
        print(f"  License:     {info.license}")
        print(f"  Gated:       {info.gated}")
        print(f"  Destination: {info.destination}")
        print(f"  Total size:  {info.total_gib:.3f} GiB ({info.total_gb:.3f} GB, {len(info.files)} files)")
        for f in info.files:
            print(f"    - {f.rfilename:<52} {f.size / 1024**2:8.2f} MiB")
    print(f"\nCombined total: {grand_total / 1024**3:.3f} GiB ({grand_total / 1e9:.3f} GB)")
    sys.exit(0)

if a.verify:
    ok_all = True
    for k in a.keys:
        rep = manager.verify_integrity(k, check_hashes=a.hashes)
        ok_all &= rep.ok
        status = "OK" if rep.ok else "FAILED"
        print(f"{k}: {status} ({rep.files_checked} files, {rep.safetensors_checked} safetensors, "
              f"{rep.sha256_checked} sha256 checked, {rep.total_bytes / 1024**2:.1f} MiB)")
        for err in rep.errors:
            print("  ERROR:", err)
    sys.exit(0 if ok_all else 1)

total_gb = sum(catalog.get(k).size_gb for k in a.keys)
print(f"Destination: {PATHS.models} (HF cache: {PATHS.hf_cache})")
print(f"Will download ~{total_gb:.2f} GB: {', '.join(a.keys)}")
if not a.yes:
    if input("Proceed? [y/N] ").strip().lower() != "y":
        sys.exit("Cancelled.")
for k in a.keys:
    if manager.is_downloaded(k):
        print(f"{k}: already downloaded")
        continue
    p = manager.download(k, confirm=True, verify_hashes=a.hashes,
                         progress=lambda frac, msg: print(f"  [{frac*100:5.1f}%] {msg}"))
    print(f"{k}: OK -> {p}  ({manager.disk_usage_gb(k):.2f} GiB on disk)")
