"""Model Manager workspace: Swiss model cards, explicit downloads, SHA-256 verification, imports."""
from __future__ import annotations

import shutil
from pathlib import Path

import gradio as gr

from ..config import PATHS
from ..models import catalog, manager
from .state import AppState
from .theme import esc, section_header, svg_icon


_MODEL_SUMMARIES: dict[str, tuple[str, list[str], str]] = {
    "sd15": (
        "Primary 4 GB text-to-image, img2img & LoRA checkpoint with fp16 weights.",
        ["SD 1.5", "fp16", "Recommended"],
        "models",
    ),
    "lcm_lora_sd15": (
        "4-8 step latent consistency accelerator for 3.5x faster local drafts.",
        ["LoRA", "4-8 Steps", "Fast Mode"],
        "bolt",
    ),
    "taesd": (
        "Ultra-lightweight VAE decoder for instant low-VRAM image decoding.",
        ["Tiny VAE", "9.8 MB", "MIT"],
        "activity",
    ),
    "sd15_inpaint": (
        "Dedicated masked-editing checkpoint for cleaner regional inpainting.",
        ["Inpaint", "SD 1.5", "fp16"],
        "generate",
    ),
    "bk_sdm_small": (
        "Compressed SD 1.5 architecture tuned for lighter, faster local runs.",
        ["Distilled", "SD 1.5", "Compact"],
        "gpu",
    ),
    "sd_turbo": (
        "Adversarial 1-4 step distilled SD 2.1 model for instant previews.",
        ["1-4 Steps", "SD 2.1", "Research"],
        "bolt",
    ),
}


def _catalog_cards_html() -> str:
    cards: list[str] = []
    for e in catalog.CATALOG.values():
        downloaded = manager.is_downloaded(e.key)
        partial = bool(manager.list_incomplete(e.key))
        if downloaded:
            used = manager.disk_usage_gb(e.key)
            status_pill = f"<span class='pf-pill pf-pill-emerald'>{svg_icon('check', 12)} {used:.2f} GiB</span>"
            card_cls = "pf-model-card is-downloaded"
        elif partial:
            status_pill = f"<span class='pf-pill pf-pill-amber'>{svg_icon('alert', 12)} Partial</span>"
            card_cls = "pf-model-card"
        else:
            status_pill = "<span class='pf-pill'>Available</span>"
            card_cls = "pf-model-card"

        short_desc, tag_list, ic_name = _MODEL_SUMMARIES.get(
            e.key,
            (e.description or f"Local {e.kind} weights.", [e.kind.upper()], "models"),
        )
        tags_html = "".join(
            f"<span class='pf-pill pf-pill-blue'>{esc(tag)}</span>" for tag in tag_list
        )
        cards.append(
            f"<div class='{card_cls}'>"
            f"  <div>"
            f"    <div class='pf-model-top'>"
            f"      <div style='display:flex;align-items:flex-start;gap:10px;min-width:0'>"
            f"        <span class='pf-section-ic'>{svg_icon(ic_name, 16)}</span>"
            f"        <div style='min-width:0'>"
            f"          <div class='pf-model-name'>{esc(e.name)}</div>"
            f"          <div class='pf-model-key'>{esc(e.key)}</div>"
            f"        </div>"
            f"      </div>"
            f"      {status_pill}"
            f"    </div>"
            f"    <div class='pf-model-desc'>{esc(short_desc)}</div>"
            f"    <div class='pf-model-tags'>{tags_html}</div>"
            f"  </div>"
            f"  <div class='pf-model-meta'>"
            f"    <span><b>{e.size_gb:.2f} GB</b></span>"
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
                "Model Catalog",
                subtitle="Curated 4 GB VRAM checkpoints, accelerators & decoders — explicit downloads only",
                badge=f"{free_gb:.1f} GB free",
                icon="models",
                badge_tone="emerald",
            )
        )
        cards_html = gr.HTML(_catalog_cards_html(), elem_classes=["pf-no-timer"])

    with gr.Row(equal_height=False):
        with gr.Column(scale=6, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Download & Verify",
                    subtitle="Inspect remote manifests, verify SHA-256 checksums or remove weights",
                    badge="SHA-256",
                    icon="shield",
                    badge_tone="blue",
                )
            )
            with gr.Row(elem_classes=["pf-align-row"]):
                model_key = gr.Dropdown(
                    choices=[(f"{e.key} — {e.name} ({e.size_gb:.2f} GB)", e.key) for e in catalog.CATALOG.values()],
                    value="sd15",
                    label="Model",
                    scale=4,
                )
                refresh_btn = gr.Button("Refresh", variant="secondary", scale=1)

            with gr.Row():
                inspect_btn = gr.Button("Inspect", variant="secondary")
                verify_btn = gr.Button("Verify SHA-256", variant="secondary")
                delete_btn = gr.Button("Delete", variant="stop")

            with gr.Row(elem_classes=["pf-align-row"]):
                confirm_cb = gr.Checkbox(label=f"Confirm download to {PATHS.models}", value=False, scale=3)
                download_btn = gr.Button("Download", variant="primary", scale=2)

            status_md = gr.Markdown("Ready", elem_classes=["pf-meta-card"])

        with gr.Column(scale=4, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Import Local Weights",
                    subtitle="Load local .safetensors SD 1.5 checkpoints or LoRA adapters",
                    badge="Offline",
                    icon="upload",
                    badge_tone="blue",
                )
            )
            ckpt_file = gr.File(label="SD 1.5 Checkpoint", file_types=[".safetensors"])
            lora_file = gr.File(label="LoRA Adapter", file_types=[".safetensors"])
            import_status = gr.Markdown("Ready", elem_classes=["pf-status-bar"])

    def _inspect(key: str):
        e = catalog.get(key)
        try:
            info = manager.inspect_remote(key)
            files_md = "\n".join(f"- `{f.rfilename}` ({f.size / 1024**2:.1f} MiB)" for f in info.files)
            return (
                f"**{info.name}** (`{info.repo_id}` · `{info.revision[:10]}`)\n\n"
                f"**Size:** {info.total_gib:.2f} GiB ({len(info.files)} files) · **License:** {info.license}\n\n"
                f"{files_md}"
            )
        except Exception as exc:
            return f"Offline ({exc}) · Catalog: **{e.size_gb:.2f} GB** · {e.license}"

    def _download(key: str, confirmed: bool, progress=gr.Progress()):
        if not confirmed:
            raise gr.Error("Check the confirmation box first.")
        e = catalog.get(key)
        progress(0.0, desc=f"Downloading {e.key}...")
        try:
            p = manager.download(
                key,
                confirm=True,
                verify_hashes=True,
                progress=lambda frac, msg: progress(frac, desc=msg),
            )
        except Exception as exc:
            raise gr.Error(str(exc))
        return _catalog_cards_html(), False, f"**Verified:** `{e.key}` at `{p}`"

    def _verify(key: str):
        rep = manager.verify_integrity(key, check_hashes=True)
        if rep.ok:
            return (
                f"**OK `{key}`** · {rep.files_checked} files · "
                f"{rep.safetensors_checked} safetensors · {rep.sha256_checked} SHA-256 ({rep.total_bytes / 1024**2:.1f} MiB)"
            )
        return f"**Failed `{key}`:** " + "; ".join(rep.errors)

    def _delete(key: str):
        if state.generator.model_key == key:
            state.generator.unload()
        manager.delete(key)
        return _catalog_cards_html(), f"Deleted `{key}`"

    def _import_ckpt(file_obj):
        if not file_obj:
            return "Ready"
        p = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        try:
            dst = manager.import_checkpoint(p)
            return f"Imported `{dst.name}`"
        except Exception as exc:
            return f"Error: {exc}"

    def _import_lora(file_obj):
        if not file_obj:
            return "Ready"
        p = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        try:
            dst = manager.import_lora(p)
            return f"Imported `{dst.name}`"
        except Exception as exc:
            return f"Error: {exc}"

    refresh_btn.click(lambda: _catalog_cards_html(), outputs=[cards_html])
    inspect_btn.click(_inspect, inputs=[model_key], outputs=[status_md])
    download_btn.click(_download, inputs=[model_key, confirm_cb], outputs=[cards_html, confirm_cb, status_md])
    verify_btn.click(_verify, inputs=[model_key], outputs=[status_md])
    delete_btn.click(_delete, inputs=[model_key], outputs=[cards_html, status_md])
    ckpt_file.change(_import_ckpt, inputs=[ckpt_file], outputs=[import_status])
    lora_file.change(_import_lora, inputs=[lora_file], outputs=[import_status])

    return {"cards_html": cards_html}
