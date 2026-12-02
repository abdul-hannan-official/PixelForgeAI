"""History & PNG Metadata Inspector workspace."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import gradio as gr

from ..config import PATHS
from ..history import read_png_params
from .state import AppState
from .theme import section_header


def build_history_tab(state: AppState) -> dict:
    items_state = gr.State([])
    selected_id_state = gr.State(None)
    selected_path_state = gr.State(None)

    with gr.Column(elem_classes=["pf-panel"]):
        gr.HTML(
            section_header(
                "Creation History",
                subtitle="Search saved local PNGs, filter favorites & inspect embedded recipes",
                badge="SQLite",
                icon="history",
                badge_tone="blue",
            )
        )
        with gr.Row(elem_classes=["pf-align-row"]):
            search_box = gr.Textbox(label="Search", placeholder="Filter prompt or model...", scale=5)
            fav_only = gr.Checkbox(label="Favorites", value=False, scale=1)
            refresh_btn = gr.Button("Refresh", variant="secondary", scale=1)

    with gr.Row(equal_height=False):
        with gr.Column(scale=7, elem_classes=["pf-panel"]):
            gallery = gr.Gallery(
                label="History",
                show_label=False,
                columns=4,
                height=560,
                object_fit="cover",
                elem_classes=["pf-canvas-gallery", "pf-recent-gallery"],
            )
        with gr.Column(scale=5, elem_classes=["pf-panel"]):
            gr.HTML(
                section_header(
                    "Recipe Inspector",
                    subtitle="Prompt, seed, sampler & local file actions",
                    icon="info",
                    badge_tone="blue",
                )
            )
            details_md = gr.Markdown("Select an image.", elem_classes=["pf-meta-card"])
            with gr.Row():
                fav_btn = gr.Button("Favorite", size="sm", variant="secondary")
                save_btn = gr.DownloadButton("Save Copy", size="sm", variant="secondary", interactive=False)
                open_folder_btn = gr.Button("Folder", size="sm", variant="secondary")
                del_btn = gr.Button("Delete", size="sm", variant="stop")
            folder_msg = gr.Markdown("", elem_classes=["pf-status-bar"], visible=False)

            with gr.Accordion("PNG Metadata Inspector", open=False):
                inspect_img = gr.Image(label="PNG File", type="filepath", height=160)
                inspect_out = gr.Code(label="Parameters", language="json")

    def _load(search: str, fav: bool):
        items = state.history.list(search=(search or "").strip(), favorites_only=bool(fav), limit=200)
        gal = [(it.path, it.caption) for it in items]
        summary = f"**{len(items)}** / {state.history.count()} images" if items else "No matching images."
        return gal, [it.id for it in items], summary, None

    def _on_select(evt: gr.SelectData, ids: list[int]):
        if not ids or evt.index >= len(ids):
            return None, None, "Select an image.", gr.update(value=None, interactive=False)
        item_id = ids[evt.index]
        it = state.history.get(item_id)
        if not it:
            return None, None, "File missing.", gr.update(value=None, interactive=False)
        ts = datetime.fromtimestamp(it.created).strftime("%Y-%m-%d %H:%M")
        star = "★" if it.favorite else ""
        md = (
            f"**#{it.id} {star}** · {ts}\n\n"
            f"**Prompt:** {it.prompt}\n\n"
            f"**Negative:** {it.negative or '—'}\n\n"
            f"`{it.mode}` · `{it.model}` · {it.width}×{it.height} · {it.steps} st · CFG {it.guidance} · `{it.sampler}` · Seed `{it.seed}` · {it.seconds:.1f}s"
        )
        exists = Path(it.path).is_file()
        return item_id, it.path, md, gr.update(value=it.path if exists else None, interactive=exists)

    def _toggle_fav(item_id, search, fav):
        if item_id is None:
            raise gr.Error("Select an image first.")
        is_fav = state.history.toggle_favorite(int(item_id))
        gal, ids, _, _ = _load(search, fav)
        return gal, ids, f"#{item_id} {'favorited' if is_fav else 'unfavorited'}."

    def _delete_item(item_id, search, fav):
        if item_id is None:
            raise gr.Error("Select an image first.")
        state.history.delete(int(item_id), delete_file=True)
        gal, ids, summary, _ = _load(search, fav)
        return gal, ids, f"Deleted #{item_id} · {summary}", None, None, gr.update(value=None, interactive=False)

    def _open_folder(sel_path):
        target = Path(sel_path).parent if sel_path and Path(sel_path).exists() else PATHS.outputs
        target.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(target))
                return gr.update(value=f"Opened `{target}`", visible=True)
        except Exception as exc:
            return gr.update(value=f"`{target}` ({exc})", visible=True)
        return gr.update(value=f"`{target}`", visible=True)

    def _inspect_png(path):
        if not path:
            return ""
        meta = read_png_params(path)
        return json.dumps(meta or {"note": "No PixelForge metadata"}, indent=2)

    refresh_btn.click(_load, inputs=[search_box, fav_only], outputs=[gallery, items_state, details_md, selected_id_state])
    search_box.submit(_load, inputs=[search_box, fav_only], outputs=[gallery, items_state, details_md, selected_id_state])
    fav_only.change(_load, inputs=[search_box, fav_only], outputs=[gallery, items_state, details_md, selected_id_state])
    gallery.select(_on_select, inputs=[items_state], outputs=[selected_id_state, selected_path_state, details_md, save_btn])
    fav_btn.click(_toggle_fav, inputs=[selected_id_state, search_box, fav_only], outputs=[gallery, items_state, details_md])
    del_btn.click(
        _delete_item,
        inputs=[selected_id_state, search_box, fav_only],
        outputs=[gallery, items_state, details_md, selected_id_state, selected_path_state, save_btn],
    )
    open_folder_btn.click(_open_folder, inputs=[selected_path_state], outputs=[folder_msg])
    inspect_img.change(_inspect_png, inputs=[inspect_img], outputs=[inspect_out])

    return {
        "load": _load,
        "gallery": gallery,
        "items_state": items_state,
        "details_md": details_md,
        "selected_id_state": selected_id_state,
    }
