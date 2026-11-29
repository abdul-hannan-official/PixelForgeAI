"""PixelForge AI entry point — launches the local Gradio Studio UI.

Usage:
  .venv\\Scripts\\python app.py
  .venv\\Scripts\\python app.py --port 7860 --no-browser
"""
from __future__ import annotations

import argparse

# Import config first so Hugging Face caches redirect to D:\PixelForgeData\models
from pixelforge import config as _cfg  # noqa: F401
from pixelforge.config import SETTINGS
from pixelforge.ui.main import launch_app


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Launch PixelForge AI Studio")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=SETTINGS.server_port, help="HTTP port")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    a = p.parse_args(argv)

    launch_app(host=a.host, port=a.port, open_browser=not a.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
