"""History & PNG Metadata Inspector tab."""
from __future__ import annotations

import json
from datetime import datetime

import gradio as gr

from ..history import read_png_params
from .state import AppState


def build_history_tab(state: AppState) -> dict:
    items_state = gr.State([])
    selected_id_state = gr.State(None)

    with gr.Row():
        search_box = gr.Textbox(label="Search prompt / negative / model", placeholder="e.g. cabin, cyberpunk...", scale=4)
        fav_only = gr.Checkbox(label="★ Favorites only", value=False, scale=1)
        refresh_btn = gr.Button("↻ Refresh", scale=1)

    with gr.Row():
        with gr.Column(scale=6):
            gallery = gr.Gallery(label="Saved Generations", columns=4, height=480, object_fit="cover")
        with gr.Column(scale=4):
            details_md = gr.Markdown("Click any image to view its prompt, seed, and settings.")
            with gr.Row():
                fav_btn = gr.Button("★ Toggle Favorite", size="sm")
                del_btn = gr.Button("🗑 Delete Image", size="sm", variant="stop")
            with gr.Accordion("PNG Metadata Inspector (any PixelForge PNG)", open=False):
                inspect_img = gr.Image(label="Drop a PixelForge PNG", type="filepath", height=180)
                inspect_out = gr.Code(label="Embedded Generation Parameters", language="json")

    def _load(search: str, fav: bool):
        items = state.history.list(search=(search or "").strip(), favorites_only=bool(fav), limit=200)
        gal = [(it.path, it.caption) for it in items]
        summary = f"Showing **{len(items)}** image(s) (total indexed: {state.history.count()})."
        return gal, [it.id for it in items], summary, None

    def _on_select(evt: gr.SelectData, ids: list[int]):
        if not ids or evt.index >= len(ids):
            return None, "No image selected."
        item_id = ids[evt.index]
        it = state.history.get(item_id)
        if not it:
            return None, "Item no longer exists."
        ts = datetime.fromtimestamp(it.created).strftime("%Y-%m-%d %H:%M:%S")
        star = "★ Favorite" if it.favorite else "Not favorited"
        md = (
            f"### #{it.id} ({star})\n"
            f"- **Created:** {ts}\n"
            f"- **Prompt:** {it.prompt}\n"
            f"- **Negative:** {it.negative or '_(none)_'}\n"
            f"- **Mode / Model:** `{it.mode}` / `{it.model}`\n"
            f"- **Size:** {it.width}×{it.height} · **Steps:** {it.steps} · **CFG:** {it.guidance}\n"
            f"- **Sampler:** `{it.sampler}` · **Seed:** `{it.seed}` · **Time:** {it.seconds:.1f}s\n"
            f"- **File:** `{it.path}`"
        )
        return item_id, md

    def _toggle_fav(item_id, search, fav):
        if item_id is None:
            raise gr.Error("Select an image first.")
        is_fav = state.history.toggle_favorite(int(item_id))
        gal, ids, _, _ = _load(search, fav)
        return gal, ids, f"Item #{item_id} {'added to' if is_fav else 'removed from'} favorites."

    def _delete_item(item_id, search, fav):
        if item_id is None:
            raise gr.Error("Select an image first.")
        state.history.delete(int(item_id), delete_file=True)
        gal, ids, summary, _ = _load(search, fav)
        return gal, ids, f"Deleted item #{item_id}. {summary}", None

    def _inspect_png(path):
        if not path:
            return ""
        meta = read_png_params(path)
        if not meta:
            return json.dumps({"note": "No PixelForge metadata found in this PNG."}, indent=2)
        return json.dumps(meta, indent=2)

    refresh_btn.click(_load, inputs=[search_box, fav_only], outputs=[gallery, items_state, details_md, selected_id_state])
    search_box.submit(_load, inputs=[search_box, fav_only], outputs=[gallery, items_state, details_md, selected_id_state])
    fav_only.change(_load, inputs=[search_box, fav_only], outputs=[gallery, items_state, details_md, selected_id_state])
    gallery.select(_on_select, inputs=[items_state], outputs=[selected_id_state, details_md])
    fav_btn.click(_toggle_fav, inputs=[selected_id_state, search_box, fav_only], outputs=[gallery, items_state, details_md])
    del_btn.click(_delete_item, inputs=[selected_id_state, search_box, fav_only], outputs=[gallery, items_state, details_md, selected_id_state])
    inspect_img.change(_inspect_png, inputs=[inspect_img], outputs=[inspect_out])

    return {"load": _load, "gallery": gallery, "items_state": items_state, "details_md": details_md, "selected_id_state": selected_id_state}
