"""Model Manager tab: curated catalog, explicit downloads, integrity check, local imports."""
from __future__ import annotations

import shutil
from pathlib import Path

import gradio as gr

from ..config import PATHS
from ..models import catalog, manager
from .state import AppState


def _catalog_table() -> list[list]:
    rows = []
    for e in catalog.CATALOG.values():
        if manager.is_downloaded(e.key):
            status = f"✅ Downloaded ({manager.disk_usage_gb(e.key):.2f} GiB)"
        elif manager.list_incomplete(e.key):
            status = "⏸ Partial (resumable)"
        else:
            status = "⬇ Not downloaded"
        rows.append([e.key, e.name, e.kind, f"{e.size_gb:.2f} GB", e.license, status])
    return rows


def build_models_tab(state: AppState) -> dict:
    keys = list(catalog.CATALOG.keys())
    free_gb = shutil.disk_usage(PATHS.root).free / 1024**3

    gr.Markdown(
        f"**Model Storage Directory:** `{PATHS.models}` (`{free_gb:.1f} GB` free on `{PATHS.root.drive or PATHS.root}`).  \n"
        "No model is ever downloaded automatically — inspect metadata first and explicitly confirm."
    )

    table = gr.Dataframe(
        headers=["Key", "Model", "Kind", "Download Size", "License", "Status"],
        value=_catalog_table(),
        interactive=False,
    )

    with gr.Row():
        model_key = gr.Dropdown(
            choices=[(f"{e.key} — {e.name} ({e.size_gb:.2f} GB)", e.key) for e in catalog.CATALOG.values()],
            value="sd15",
            label="Select Catalog Model",
            scale=3,
        )
        refresh_btn = gr.Button("↻ Refresh Table", scale=1)

    with gr.Row():
        inspect_btn = gr.Button("🔍 Inspect Remote Info (No Download)")
        verify_btn = gr.Button("🛡 Verify Integrity (SHA-256)")
        delete_btn = gr.Button("🗑 Delete Cached Model", variant="stop")

    with gr.Row():
        confirm_cb = gr.Checkbox(
            label="I confirm downloading the selected model into D:\\PixelForgeData\\models",
            value=False,
            scale=3,
        )
        download_btn = gr.Button("⬇ Download / Resume Selected", variant="primary", scale=2)

    status_md = gr.Markdown("Select a model above to inspect, verify, or download.")

    with gr.Accordion("Import Local .safetensors (Base Checkpoint or LoRA)", open=False):
        gr.Markdown("Safely copies a local `.safetensors` file into your PixelForge data directory (originals are untouched).")
        with gr.Row():
            ckpt_file = gr.File(label="Import SD 1.5 Checkpoint (.safetensors)", file_types=[".safetensors"])
            lora_file = gr.File(label="Import LoRA Adapter (.safetensors)", file_types=[".safetensors"])
        import_status = gr.Markdown("")

    def _inspect(key: str):
        e = catalog.get(key)
        try:
            info = manager.inspect_remote(key)
            files_md = "\n".join(f"  - `{f.rfilename}` ({f.size / 1024**2:.2f} MiB)" for f in info.files)
            return (
                f"### {info.name} (`{key}`)\n"
                f"- **Source:** https://huggingface.co/{info.repo_id} (rev `{info.revision[:12]}`)\n"
                f"- **Exact download size:** **{info.total_gib:.3f} GiB** ({info.total_gb:.3f} GB, {len(info.files)} files)\n"
                f"- **License:** {info.license} — {e.license_notes}\n"
                f"- **Gated:** {info.gated} · **Destination:** `{info.destination}`\n\n"
                f"**Files:**\n{files_md}"
            )
        except Exception as exc:
            return f"Could not reach Hugging Face Hub ({exc}). Local catalog estimate: **{e.size_gb:.2f} GB**, license: {e.license}."

    def _download(key: str, confirmed: bool, progress=gr.Progress()):
        if not confirmed:
            raise gr.Error("Check the confirmation box before downloading model weights.")
        e = catalog.get(key)
        progress(0.0, desc=f"Starting {e.name}...")
        try:
            p = manager.download(
                key,
                confirm=True,
                verify_hashes=True,
                progress=lambda frac, msg: progress(frac, desc=msg),
            )
        except Exception as exc:
            raise gr.Error(str(exc))
        return _catalog_table(), False, f"✅ **{e.name}** downloaded and SHA-256 verified at `{p}`."

    def _verify(key: str):
        rep = manager.verify_integrity(key, check_hashes=True)
        if rep.ok:
            return (
                f"✅ **`{key}` passed integrity check**: {rep.files_checked} files, "
                f"{rep.safetensors_checked} safetensors headers valid, "
                f"{rep.sha256_checked} SHA-256 checksums matched ({rep.total_bytes / 1024**2:.1f} MiB)."
            )
        errs = "\n".join(f"- {er}" for er in rep.errors)
        return f"❌ **`{key}` failed integrity check:**\n{errs}"

    def _delete(key: str):
        if state.generator.model_key == key:
            state.generator.unload()
        manager.delete(key)
        return _catalog_table(), f"Deleted cached files for `{key}` from `{PATHS.hf_cache}`."

    def _import_ckpt(file_obj):
        if not file_obj:
            return ""
        p = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        try:
            dst = manager.import_checkpoint(p)
            return f"✅ Imported checkpoint to `{dst}`."
        except Exception as exc:
            return f"❌ {exc}"

    def _import_lora(file_obj):
        if not file_obj:
            return ""
        p = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        try:
            dst = manager.import_lora(p)
            return f"✅ Imported LoRA to `{dst}`."
        except Exception as exc:
            return f"❌ {exc}"

    refresh_btn.click(lambda: _catalog_table(), outputs=[table])
    inspect_btn.click(_inspect, inputs=[model_key], outputs=[status_md])
    download_btn.click(_download, inputs=[model_key, confirm_cb], outputs=[table, confirm_cb, status_md])
    verify_btn.click(_verify, inputs=[model_key], outputs=[status_md])
    delete_btn.click(_delete, inputs=[model_key], outputs=[table, status_md])
    ckpt_file.change(_import_ckpt, inputs=[ckpt_file], outputs=[import_status])
    lora_file.change(_import_lora, inputs=[lora_file], outputs=[import_status])

    return {"table": table}
