"""Model Manager workspace: Swiss model cards, explicit downloads, SHA-256 verification, imports."""
from __future__ import annotations

import shutil
from pathlib import Path

import gradio as gr

from ..config import PATHS
from ..models import catalog, manager
from .state import AppState
from .theme import esc, section_header, status_callout, svg_icon


def _catalog_cards_html() -> str:
    cards: list[str] = []
    for e in catalog.CATALOG.values():
        downloaded = manager.is_downloaded(e.key)
        partial = bool(manager.list_incomplete(e.key))
        if downloaded:
            used = manager.disk_usage_gb(e.key)
            status_pill = (
                f"<span class='pf-pill pf-pill-emerald'>"
                f"{svg_icon('check', 13)} Downloaded ({used:.2f} GiB)</span>"
            )
            card_cls = "pf-model-card is-downloaded"
        elif partial:
            status_pill = (
                f"<span class='pf-pill pf-pill-amber'>"
                f"{svg_icon('alert', 13)} Partial (resumable)</span>"
            )
            card_cls = "pf-model-card"
        else:
            status_pill = "<span class='pf-pill'>Not downloaded</span>"
            card_cls = "pf-model-card"

        rec_pill = "<span class='pf-pill pf-pill-violet'>Recommended</span>" if e.recommended else ""
        kind_pill = f"<span class='pf-pill pf-pill-cyan'>{esc(e.kind.upper())}</span>"
        cards.append(
            f"<div class='{card_cls}'>"
            f"  <div>"
            f"    <div class='pf-model-top'>"
            f"      <div>"
            f"        <div class='pf-model-name'>{esc(e.name)}</div>"
            f"        <div class='pf-model-key'>{esc(e.key)} · {esc(e.repo_id)}</div>"
            f"      </div>"
            f"      {status_pill}"
            f"    </div>"
            f"    <div style='display:flex;gap:6px;flex-wrap:wrap;margin:10px 0 8px 0'>{kind_pill}{rec_pill}</div>"
            f"    <div class='pf-model-desc'>{esc(e.description)}</div>"
            f"  </div>"
            f"  <div class='pf-model-meta'>"
            f"    <span><b>{e.size_gb:.2f} GB</b> ({e.size_gib:.2f} GiB)</span>"
            f"    <span class='pf-model-lic' title='{esc(e.license)}'>{esc(e.license)}</span>"
            f"  </div>"
            f"</div>"
        )
    return "<div class='pf-model-grid'>" + "".join(cards) + "</div>"


def build_models_tab(state: AppState) -> dict:
    free_gb = shutil.disk_usage(PATHS.root).free / 1024**3

    with gr.Column(elem_classes=["pf-panel"]):
        gr.HTML(
            section_header(
                "Curated 4 GB Model Catalog",
                f"Stored in {PATHS.models} ({free_gb:.1f} GB free) · Explicit downloads with SHA-256 verification",
                badge="Explicit Downloads",
                icon="models",
                badge_tone="emerald",
            )
        )
        cards_html = gr.HTML(_catalog_cards_html(), elem_classes=["pf-no-timer"])

    with gr.Row(equal_height=False):
        with gr.Column(scale=6, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Download, Verify & Manage",
                    "Inspect exact Hugging Face files and confirm explicitly before downloading weights",
                    icon="shield",
                )
            )
            with gr.Row(elem_classes=["pf-align-row"]):
                model_key = gr.Dropdown(
                    choices=[(f"{e.key} — {e.name} ({e.size_gb:.2f} GB)", e.key) for e in catalog.CATALOG.values()],
                    value="sd15",
                    label="Selected Catalog Model",
                    scale=4,
                )
                refresh_btn = gr.Button("Refresh", variant="secondary", scale=1)

            with gr.Row():
                inspect_btn = gr.Button("Inspect Remote Info", variant="secondary")
                verify_btn = gr.Button("Verify SHA-256", variant="secondary")
                delete_btn = gr.Button("Delete Cached Model", variant="stop")

            gr.HTML(
                status_callout(
                    "info",
                    "Explicit Download Guard",
                    "Interrupted transfers resume automatically from partial blobs and verify safetensors headers plus SHA-256 digests.",
                    icon="shield",
                )
            )
            with gr.Row(elem_classes=["pf-align-row"]):
                confirm_cb = gr.Checkbox(
                    label=f"I confirm downloading the selected model into {PATHS.models}",
                    value=False,
                    scale=3,
                )
                download_btn = gr.Button("Download / Resume", variant="primary", scale=2)

            status_md = gr.Markdown(
                "Select a model above to inspect metadata, verify SHA-256 integrity, or download.",
                elem_classes=["pf-meta-card"],
            )

        with gr.Column(scale=4, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Import Local .safetensors",
                    "Safely copies local weights into PixelForge (original files are untouched)",
                    icon="upload",
                )
            )
            ckpt_file = gr.File(label="SD 1.5 Base Checkpoint (.safetensors)", file_types=[".safetensors"])
            lora_file = gr.File(label="LoRA Adapter (.safetensors)", file_types=[".safetensors"])
            import_status = gr.Markdown(
                "Drop a local `.safetensors` file above to copy it safely into PixelForge.",
                elem_classes=["pf-status-bar"],
            )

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
        return _catalog_cards_html(), False, f"**Verified:** `{e.name}` downloaded and SHA-256 verified at `{p}`."

    def _verify(key: str):
        rep = manager.verify_integrity(key, check_hashes=True)
        if rep.ok:
            return (
                f"**`{key}` passed integrity check:** {rep.files_checked} files, "
                f"{rep.safetensors_checked} safetensors headers valid, "
                f"{rep.sha256_checked} SHA-256 checksums matched ({rep.total_bytes / 1024**2:.1f} MiB)."
            )
        errs = "\n".join(f"- {er}" for er in rep.errors)
        return f"**`{key}` failed integrity check:**\n{errs}\n\nRecovery: re-run Download / Resume with confirmation checked."

    def _delete(key: str):
        if state.generator.model_key == key:
            state.generator.unload()
        manager.delete(key)
        return _catalog_cards_html(), f"Deleted cached files for `{key}` from `{PATHS.hf_cache}`."

    def _import_ckpt(file_obj):
        if not file_obj:
            return "Drop a local `.safetensors` file above to copy it safely into PixelForge."
        p = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        try:
            dst = manager.import_checkpoint(p)
            return f"**Imported checkpoint:** `{dst}`"
        except Exception as exc:
            return f"**Import failed:** {exc}"

    def _import_lora(file_obj):
        if not file_obj:
            return "Drop a local `.safetensors` file above to copy it safely into PixelForge."
        p = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        try:
            dst = manager.import_lora(p)
            return f"**Imported LoRA:** `{dst}`"
        except Exception as exc:
            return f"**Import failed:** {exc}"

    refresh_btn.click(lambda: _catalog_cards_html(), outputs=[cards_html])
    inspect_btn.click(_inspect, inputs=[model_key], outputs=[status_md])
    download_btn.click(_download, inputs=[model_key, confirm_cb], outputs=[cards_html, confirm_cb, status_md])
    verify_btn.click(_verify, inputs=[model_key], outputs=[status_md])
    delete_btn.click(_delete, inputs=[model_key], outputs=[cards_html, status_md])
    ckpt_file.change(_import_ckpt, inputs=[ckpt_file], outputs=[import_status])
    lora_file.change(_import_lora, inputs=[lora_file], outputs=[import_status])

    return {"cards_html": cards_html}
