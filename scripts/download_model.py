"""Download catalog models explicitly (never automatic).

Usage:
  .venv\\Scripts\\python scripts\\download_model.py --list
  .venv\\Scripts\\python scripts\\download_model.py sd15 lcm_lora_sd15 taesd --yes
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pixelforge.config import PATHS  # noqa: E402
from pixelforge.models import catalog, manager  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("keys", nargs="*")
ap.add_argument("--list", action="store_true")
ap.add_argument("--yes", action="store_true", help="confirm the download")
a = ap.parse_args()

if a.list or not a.keys:
    for e in catalog.CATALOG.values():
        status = "downloaded" if manager.is_downloaded(e.key) else "-"
        print(f"{e.key:<15} {e.size_gb:>5.2f} GB  {status:<10}  {e.name}  [{e.license}]")
    sys.exit(0)

total = sum(catalog.get(k).size_gb for k in a.keys)
print(f"Target: {PATHS.hf_cache}\nWill download ~{total:.2f} GB: {', '.join(a.keys)}")
if not a.yes:
    if input("Proceed? [y/N] ").strip().lower() != "y":
        sys.exit("Cancelled.")
for k in a.keys:
    if manager.is_downloaded(k):
        print(f"{k}: already downloaded")
        continue
    p = manager.download(k, confirm=True, progress=lambda f, m: print("  ", m))
    print(f"{k}: OK -> {p}  ({manager.disk_usage_gb(k):.2f} GB on disk)")
