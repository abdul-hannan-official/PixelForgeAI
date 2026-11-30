"""PixelForge AI Design System — built with UI/UX Pro Max (MASTER.md).

Design System Tokens (design-system/pixelforge-ai/MASTER.md):
- Style: Minimalism & Swiss Style + Dark Mode (OLED-tuned slate)
- Palette ("Editor violet + filter cyan on dark"):
    --color-background:        #0F172A (outer canvas #0B1120)
    --color-card:              #192134
    --color-muted:             #171939
    --color-primary:           #7C3AED (Editor Violet — creative CTAs, active ring)
    --color-secondary:         #6366F1 (Indigo)
    --color-accent:            #0891B2 / #22D3EE (Filter Cyan — telemetry, progress, focus)
    --color-foreground:        #FFFFFF / #F8FAFC
    --color-muted-foreground:  #94A3B8 (>= 4.9:1 contrast on #192134, >= 7.0:1 on #0F172A)
    --color-border:            rgba(255, 255, 255, 0.08)
    --color-destructive:       #DC2626
- Typography: Inter precision scale + monospace tabular-nums (100% local offline stack).
- Icons: Consistent 1.75px-stroke vector SVGs with aria-hidden="true" (zero emojis).
- Interaction: Smooth 180-220ms color/border/shadow transitions (zero layout-shifting hover jitter),
  WCAG 2.2 2px focus-visible outlines, and prefers-reduced-motion support.
"""
from __future__ import annotations

import html
import urllib.parse

import gradio as gr


# --------------------------------------------------------------------------- #
# Consistent 1.75px-stroke Vector SVG Icon Set (100% offline, zero emojis)
# --------------------------------------------------------------------------- #
SVG_LOGO = """
<svg width="34" height="34" viewBox="0 0 34 34" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="pfBrandGrad" x1="0" y1="0" x2="34" y2="34" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="55%" stop-color="#6366F1"/>
      <stop offset="100%" stop-color="#0891B2"/>
    </linearGradient>
  </defs>
  <rect width="34" height="34" rx="9" fill="url(#pfBrandGrad)"/>
  <path d="M10 12.2L17 8L24 12.2V20.8L17 25L10 20.8V12.2Z" stroke="#FFFFFF" stroke-width="1.75" stroke-linejoin="round" fill="rgba(255,255,255,0.12)"/>
  <path d="M17 8V16.5M17 16.5L24 12.2M17 16.5L10 12.2" stroke="rgba(255,255,255,0.65)" stroke-width="1.4" stroke-linecap="round"/>
  <circle cx="17" cy="16.5" r="2.5" fill="#22D3EE"/>
</svg>
"""

_ICON_PATHS: dict[str, str] = {
    "dashboard": '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
    "generate": '<path d="m12 3-1.8 5.4a2 2 0 0 1-1.3 1.3L3.5 11.5l5.4 1.8a2 2 0 0 1 1.3 1.3L12 20l1.8-5.4a2 2 0 0 1 1.3-1.3l5.4-1.8-5.4-1.8a2 2 0 0 1-1.3-1.3Z"/><path d="M19 3v4M21 5h-4"/>',
    "history": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>',
    "models": '<path d="M12 2 2 7l10 5 10-5-10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "scratch": '<path d="M9 3h6"/><path d="M10 3v6.5L4.8 18.4A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.6L14 9.5V3"/><path d="M8.5 14h7"/>',
    "lora": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="2" y1="14" x2="6" y2="14"/><line x1="10" y1="8" x2="14" y2="8"/><line x1="18" y1="16" x2="22" y2="16"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/>',
    "gpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "disk": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m9 12 2 2 4-4"/>',
    "alert": '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "info": '<circle cx="12" cy="12" r="9"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
    "bolt": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "checkpoint": '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/>',
}


def svg_icon(name: str, size: int = 16, cls: str = "") -> str:
    body = _ICON_PATHS.get(name, _ICON_PATHS["info"])
    c = f' class="{cls}"' if cls else ""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true"{c}>{body}</svg>'
    )


def _svg_data_uri(name: str) -> str:
    body = _ICON_PATHS[name]
    raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="black" stroke-width="1.85" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
    )
    return "data:image/svg+xml," + urllib.parse.quote(raw, safe="")


# Backwards-compatible exports
SVG_GPU = svg_icon("gpu", 16)
SVG_SPARK = svg_icon("activity", 16)
SVG_LAYERS = svg_icon("models", 16)
SVG_IMAGE = svg_icon("history", 16)
SVG_DISK = svg_icon("disk", 16)
SVG_SHIELD = svg_icon("shield", 16)


def esc(val) -> str:
    return html.escape(str(val))


def section_header(
    title: str,
    subtitle: str,
    badge: str = "",
    icon: str = "",
    badge_tone: str = "cyan",
) -> str:
    ic_html = f"<span class='pf-section-ic'>{svg_icon(icon, 17)}</span>" if icon else ""
    tone_cls = {
        "cyan": "pf-pill-cyan",
        "violet": "pf-pill-violet",
        "emerald": "pf-pill-emerald",
        "amber": "pf-pill-amber",
    }.get(badge_tone, "pf-pill-cyan")
    badge_html = f"<span class='pf-pill {tone_cls}'>{esc(badge)}</span>" if badge else ""
    return (
        "<div class='pf-section-head'>"
        "  <div class='pf-section-head-main'>"
        f"    {ic_html}"
        "    <div>"
        f"      <div class='pf-section-title'>{esc(title)} {badge_html}</div>"
        f"      <div class='pf-section-sub'>{esc(subtitle)}</div>"
        "    </div>"
        "  </div>"
        "</div>"
    )


def empty_state(icon: str, title: str, description: str, hint: str = "") -> str:
    hint_html = f"<div class='pf-empty-hint'>{esc(hint)}</div>" if hint else ""
    return (
        "<div class='pf-empty'>"
        f"  <div class='pf-empty-ic'>{svg_icon(icon, 24)}</div>"
        f"  <div class='pf-empty-title'>{esc(title)}</div>"
        f"  <div class='pf-empty-desc'>{esc(description)}</div>"
        f"  {hint_html}"
        "</div>"
    )


def status_callout(tone: str, title: str, body: str, icon: str = "") -> str:
    role = "alert" if tone == "error" else "status"
    ic_name = icon or {"success": "check", "error": "alert", "warning": "alert", "info": "info"}.get(tone, "info")
    return (
        f"<div class='pf-callout pf-callout-{tone}' role='{role}' aria-live='polite'>"
        f"  <span class='pf-callout-ic'>{svg_icon(ic_name, 16)}</span>"
        f"  <div><b>{esc(title)}</b> — {esc(body)}</div>"
        "</div>"
    )


def build_studio_theme() -> gr.themes.Base:
    """Gradio 6 theme wired directly to UI/UX Pro Max MASTER.md tokens."""
    sans = gr.themes.Font("Inter")
    mono = gr.themes.Font("Cascadia Code")
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.cyan,
        neutral_hue=gr.themes.colors.slate,
        font=[sans, "Segoe UI Variable", "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
        font_mono=[mono, "Fira Code", "Consolas", "ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_sm,  # Density 8/10
        text_size=gr.themes.sizes.text_md,
    )
    tokens = dict(
        body_background_fill="#0B1120",
        body_background_fill_dark="#0B1120",
        body_text_color="#F8FAFC",
        body_text_color_dark="#F8FAFC",
        body_text_color_subdued="#94A3B8",
        body_text_color_subdued_dark="#94A3B8",
        background_fill_primary="#0F172A",
        background_fill_primary_dark="#0F172A",
        background_fill_secondary="#192134",
        background_fill_secondary_dark="#192134",
        block_background_fill="#192134",
        block_background_fill_dark="#192134",
        block_border_color="rgba(255, 255, 255, 0.08)",
        block_border_color_dark="rgba(255, 255, 255, 0.08)",
        block_border_width="1px",
        block_label_background_fill="#151D2F",
        block_label_background_fill_dark="#151D2F",
        block_label_text_color="#CBD5E1",
        block_label_text_color_dark="#CBD5E1",
        block_title_text_color="#F8FAFC",
        block_title_text_color_dark="#F8FAFC",
        block_shadow="0 4px 16px rgba(2, 6, 23, 0.35)",
        block_shadow_dark="0 4px 16px rgba(2, 6, 23, 0.35)",
        panel_background_fill="#192134",
        panel_background_fill_dark="#192134",
        panel_border_color="rgba(255, 255, 255, 0.08)",
        panel_border_color_dark="rgba(255, 255, 255, 0.08)",
        border_color_primary="rgba(255, 255, 255, 0.10)",
        border_color_primary_dark="rgba(255, 255, 255, 0.10)",
        border_color_accent="#7C3AED",
        border_color_accent_dark="#7C3AED",
        input_background_fill="#111827",
        input_background_fill_dark="#111827",
        input_background_fill_focus="#131C31",
        input_background_fill_focus_dark="#131C31",
        input_border_color="rgba(148, 163, 184, 0.22)",
        input_border_color_dark="rgba(148, 163, 184, 0.22)",
        input_border_color_focus="#7C3AED",
        input_border_color_focus_dark="#7C3AED",
        input_placeholder_color="#94A3B8",
        input_placeholder_color_dark="#94A3B8",
        button_primary_background_fill="linear-gradient(135deg, #7C3AED 0%, #6366F1 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #7C3AED 0%, #6366F1 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #8B5CF6 0%, #7579F7 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #8B5CF6 0%, #7579F7 100%)",
        button_primary_border_color="#8B5CF6",
        button_primary_border_color_dark="#8B5CF6",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill="#1E293B",
        button_secondary_background_fill_dark="#1E293B",
        button_secondary_background_fill_hover="#273549",
        button_secondary_background_fill_hover_dark="#273549",
        button_secondary_border_color="rgba(148, 163, 184, 0.24)",
        button_secondary_border_color_dark="rgba(148, 163, 184, 0.24)",
        button_secondary_text_color="#F1F5F9",
        button_secondary_text_color_dark="#F1F5F9",
        button_cancel_background_fill="rgba(220, 38, 38, 0.16)",
        button_cancel_background_fill_dark="rgba(220, 38, 38, 0.16)",
        button_cancel_background_fill_hover="rgba(220, 38, 38, 0.28)",
        button_cancel_background_fill_hover_dark="rgba(220, 38, 38, 0.28)",
        button_cancel_border_color="rgba(248, 113, 113, 0.45)",
        button_cancel_border_color_dark="rgba(248, 113, 113, 0.45)",
        button_cancel_text_color="#FECACA",
        button_cancel_text_color_dark="#FECACA",
        checkbox_background_color="#111827",
        checkbox_background_color_dark="#111827",
        checkbox_background_color_selected="#7C3AED",
        checkbox_background_color_selected_dark="#7C3AED",
        checkbox_border_color="rgba(148, 163, 184, 0.35)",
        checkbox_border_color_dark="rgba(148, 163, 184, 0.35)",
        checkbox_border_color_selected="#8B5CF6",
        checkbox_border_color_selected_dark="#8B5CF6",
        slider_color="#0891B2",
        slider_color_dark="#22D3EE",
        table_even_background_fill="#131B2E",
        table_even_background_fill_dark="#131B2E",
        table_odd_background_fill="#192134",
        table_odd_background_fill_dark="#192134",
        table_row_focus="#222F4A",
        table_row_focus_dark="#222F4A",
        code_background_fill="#0B1120",
        code_background_fill_dark="#0B1120",
        color_accent="#0891B2",
        color_accent_soft="rgba(8, 145, 178, 0.18)",
        color_accent_soft_dark="rgba(8, 145, 178, 0.18)",
        shadow_drop="0 4px 12px rgba(2, 6, 23, 0.35)",
        shadow_drop_lg="0 12px 28px rgba(2, 6, 23, 0.48)",
    )
    return theme.set(**tokens)


FORCE_DARK_JS = """
() => {
  document.documentElement.classList.add('dark');
  document.body.classList.add('dark');
}
"""


_TAB_ICON_CSS = "\n".join(
    f""".pf-main-tabs [role="tablist"] > button[role="tab"]:nth-of-type({idx})::before {{
    content: "";
    display: inline-block;
    width: 15px;
    height: 15px;
    margin-right: 7px;
    flex-shrink: 0;
    background-color: currentColor;
    -webkit-mask: url("{_svg_data_uri(icon_name)}") no-repeat center / contain;
    mask: url("{_svg_data_uri(icon_name)}") no-repeat center / contain;
}}"""
    for idx, icon_name in enumerate(
        ["dashboard", "generate", "history", "models", "scratch", "lora", "settings"],
        start=1,
    )
)


STUDIO_CSS = f"""
/* ==================== UI/UX Pro Max MASTER.md Tokens ==================== */
:root, .dark {{
    color-scheme: dark;
    --color-primary: #7C3AED;
    --color-primary-bright: #A78BFA;
    --color-secondary: #6366F1;
    --color-accent: #0891B2;
    --color-accent-bright: #22D3EE;
    --color-background: #0F172A;
    --color-canvas: #0B1120;
    --color-card: #192134;
    --color-card-elevated: #1E293B;
    --color-muted: #171939;
    --color-foreground: #F8FAFC;
    --color-muted-foreground: #94A3B8;
    --color-border: rgba(255, 255, 255, 0.08);
    --color-border-hover: rgba(255, 255, 255, 0.16);
    --color-destructive: #DC2626;
    --color-emerald: #22C55E;
    --color-amber: #F59E0B;
    --color-ring: #7C3AED;

    /* Density 8/10 Spacing Scale (MASTER.md) */
    --space-xs: 2px;
    --space-sm: 4px;
    --space-md: 8px;
    --space-lg: 12px;
    --space-xl: 16px;
    --space-2xl: 24px;
    --space-3xl: 32px;

    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 14px;
    --transition-fast: 180ms cubic-bezier(0.2, 0.8, 0.2, 1);
}}

body, .gradio-container {{
    background:
        radial-gradient(960px 360px at 8% -6%, rgba(124, 58, 237, 0.15), transparent 60%),
        radial-gradient(880px 340px at 92% -8%, rgba(8, 145, 178, 0.14), transparent 58%),
        var(--color-canvas) !important;
    color: var(--color-foreground) !important;
    min-height: 100vh;
    font-feature-settings: "cv02", "cv03", "cv04", "cv11";
}}

.gradio-container {{
    max-width: 1520px !important;
    margin: 0 auto !important;
    padding: var(--space-lg) var(--space-2xl) var(--space-3xl) var(--space-2xl) !important;
}}
@media (max-width: 900px) {{
    .gradio-container {{
        padding: var(--space-md) var(--space-lg) var(--space-2xl) var(--space-lg) !important;
    }}
}}

footer, .built-with {{ display: none !important; }}

/* WCAG 2.2 visible focus indicators & pointer discipline */
button, a, select, input[type="checkbox"], input[type="radio"], [role="tab"], [role="button"] {{
    cursor: pointer !important;
}}
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible, [tabindex]:focus-visible {{
    outline: 2px solid var(--color-accent-bright) !important;
    outline-offset: 2px !important;
}}

/* Custom sleek dark scrollbars */
::-webkit-scrollbar {{ width: 8px; height: 8px; }}
::-webkit-scrollbar-track {{ background: #0B1120; }}
::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 99px; }}
::-webkit-scrollbar-thumb:hover {{ background: #475569; }}

/* ==================== Top Studio Brand Bar ==================== */
.pf-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-xl);
    flex-wrap: wrap;
    padding: var(--space-lg) var(--space-xl);
    margin-bottom: var(--space-lg);
    border-radius: var(--radius-lg);
    background: linear-gradient(135deg, rgba(25, 33, 52, 0.96) 0%, rgba(15, 23, 42, 0.96) 100%);
    border: 1px solid var(--color-border);
    box-shadow: 0 8px 28px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}}
.pf-brand {{
    display: flex;
    align-items: center;
    gap: var(--space-lg);
}}
.pf-brand-title {{
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    gap: var(--space-md);
}}
.pf-brand-sub {{
    font-size: 0.8rem;
    color: var(--color-muted-foreground);
    margin-top: 2px;
}}
.pf-topbar-badges {{
    display: flex;
    align-items: center;
    gap: var(--space-md);
    flex-wrap: wrap;
}}

/* ==================== Semantic Pills & Status Badges ==================== */
.pf-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid var(--color-border);
    background: rgba(15, 23, 42, 0.72);
    color: #E2E8F0;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}}
.pf-pill-violet {{
    background: rgba(124, 58, 237, 0.18);
    border-color: rgba(167, 139, 250, 0.42);
    color: #DDD6FE;
}}
.pf-pill-cyan {{
    background: rgba(8, 145, 178, 0.18);
    border-color: rgba(34, 211, 238, 0.42);
    color: #A5F3FC;
}}
.pf-pill-emerald {{
    background: rgba(34, 197, 94, 0.14);
    border-color: rgba(74, 222, 128, 0.38);
    color: #BBF7D0;
}}
.pf-pill-amber {{
    background: rgba(245, 158, 11, 0.16);
    border-color: rgba(251, 191, 36, 0.42);
    color: #FDE68A;
}}
.pf-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--color-emerald);
    box-shadow: 0 0 8px rgba(34, 197, 94, 0.75);
}}

/* ==================== Swiss Studio Navigation Bar (Vector Icons) ==================== */
.pf-main-tabs [role="tablist"] {{
    background: rgba(15, 23, 42, 0.92) !important;
    border: 1px solid var(--color-border) !important;
    border-radius: var(--radius-md) !important;
    padding: 5px !important;
    margin-bottom: var(--space-xl) !important;
    gap: 4px !important;
    box-shadow: 0 4px 16px rgba(2, 6, 23, 0.32);
}}
.pf-main-tabs [role="tablist"] > button[role="tab"] {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    padding: 8px 13px !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    color: var(--color-muted-foreground) !important;
    background: transparent !important;
    transition: background-color var(--transition-fast), color var(--transition-fast), border-color var(--transition-fast) !important;
}}
.pf-main-tabs [role="tablist"] > button[role="tab"]:hover {{
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.05) !important;
}}
.pf-main-tabs [role="tablist"] > button[role="tab"][aria-selected="true"],
.pf-main-tabs [role="tablist"] > button[role="tab"].selected {{
    color: #FFFFFF !important;
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.28) 0%, rgba(8, 145, 178, 0.22) 100%) !important;
    border-color: rgba(167, 139, 250, 0.45) !important;
    box-shadow: inset 0 -2px 0 var(--color-accent-bright) !important;
}}
.pf-main-tabs [role="tablist"] > button[role="tab"].selected::after {{ display: none !important; }}

{_TAB_ICON_CSS}

@media (max-width: 1180px) {{
    .pf-main-tabs [role="tablist"] > button[role="tab"] {{
        padding: 7px 9px !important;
        font-size: 0.80rem !important;
    }}
}}

/* ==================== Swiss Panels & Section Headers ==================== */
.pf-panel {{
    background: var(--color-card) !important;
    border: 1px solid var(--color-border) !important;
    border-radius: var(--radius-lg) !important;
    padding: var(--space-xl) !important;
    box-shadow: 0 6px 24px rgba(2, 6, 23, 0.34) !important;
}}
.pf-section-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: var(--space-lg);
    padding-bottom: var(--space-md);
    border-bottom: 1px solid var(--color-border);
}}
.pf-section-head-main {{
    display: flex;
    align-items: flex-start;
    gap: var(--space-md);
}}
.pf-section-ic {{
    width: 32px;
    height: 32px;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(8, 145, 178, 0.14);
    border: 1px solid rgba(34, 211, 238, 0.28);
    color: var(--color-accent-bright);
    flex-shrink: 0;
    margin-top: 1px;
}}
.pf-section-title {{
    font-size: 0.98rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #F8FAFC;
    display: flex;
    align-items: center;
    gap: var(--space-md);
    flex-wrap: wrap;
}}
.pf-section-sub {{
    font-size: 0.81rem;
    color: var(--color-muted-foreground);
    margin-top: 2px;
    line-height: 1.4;
}}

/* ==================== Dashboard Hero & Telemetry KPI Grid ==================== */
.pf-hero {{
    padding: var(--space-2xl);
    border-radius: var(--radius-lg);
    background:
        radial-gradient(580px 220px at 96% 12%, rgba(8, 145, 178, 0.20), transparent 68%),
        radial-gradient(500px 220px at 6% 90%, rgba(124, 58, 237, 0.18), transparent 68%),
        linear-gradient(135deg, #192134 0%, #0F172A 100%);
    border: 1px solid var(--color-border);
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.42);
    margin-bottom: var(--space-lg);
}}
.pf-hero-eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--color-accent-bright);
    margin-bottom: var(--space-md);
}}
.pf-hero h2 {{
    margin: 0 0 var(--space-md) 0;
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(90deg, #FFFFFF 0%, #CBD5E1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.pf-hero p {{
    margin: 0;
    font-size: 0.90rem;
    color: #CBD5E1;
    max-width: 780px;
    line-height: 1.55;
}}

.pf-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: var(--space-lg);
    margin: var(--space-sm) 0 var(--space-lg) 0;
}}
@media (max-width: 1080px) {{
    .pf-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 600px) {{
    .pf-kpi-grid {{ grid-template-columns: 1fr; }}
}}
.pf-kpi {{
    background: var(--color-card);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    padding: var(--space-xl);
    transition: border-color var(--transition-fast), background-color var(--transition-fast);
    box-shadow: 0 4px 16px rgba(2, 6, 23, 0.28);
}}
.pf-kpi:hover {{
    border-color: rgba(34, 211, 238, 0.36);
    background: #1D263B;
}}
.pf-kpi-label {{
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--color-muted-foreground);
    margin-bottom: var(--space-md);
}}
.pf-kpi-label svg {{ color: var(--color-accent-bright); }}
.pf-kpi-value {{
    font-size: 1.24rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.25;
    font-variant-numeric: tabular-nums;
}}
.pf-kpi-sub {{
    font-size: 0.78rem;
    color: var(--color-muted-foreground);
    margin-top: 6px;
    font-family: 'Cascadia Code', 'Fira Code', Consolas, monospace;
    font-variant-numeric: tabular-nums;
}}
.pf-bar {{
    height: 6px;
    border-radius: 99px;
    background: #0F172A;
    margin-top: 10px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.06);
}}
.pf-bar-fill {{
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #7C3AED 0%, #0891B2 60%, #22D3EE 100%);
    transition: width 300ms ease;
}}

/* ==================== Swiss Model Cards Grid ==================== */
.pf-model-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--space-lg);
    margin-bottom: var(--space-md);
}}
@media (max-width: 1120px) {{
    .pf-model-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 680px) {{
    .pf-model-grid {{ grid-template-columns: 1fr; }}
}}
.pf-model-card {{
    background: #131B2E;
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    padding: var(--space-xl);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: var(--space-lg);
    transition: border-color var(--transition-fast), background-color var(--transition-fast);
}}
.pf-model-card:hover {{
    border-color: rgba(167, 139, 250, 0.45);
    background: #172138;
}}
.pf-model-card.is-downloaded {{
    border-color: rgba(34, 197, 94, 0.34);
}}
.pf-model-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: var(--space-md);
}}
.pf-model-name {{
    font-size: 0.95rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.3;
}}
.pf-model-key {{
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 0.74rem;
    color: var(--color-muted-foreground);
    margin-top: 3px;
}}
.pf-model-desc {{
    font-size: 0.82rem;
    color: #CBD5E1;
    line-height: 1.45;
}}
.pf-model-meta {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-md);
    flex-wrap: nowrap;
    padding-top: var(--space-md);
    border-top: 1px solid var(--color-border);
    font-size: 0.76rem;
    color: var(--color-muted-foreground);
    font-variant-numeric: tabular-nums;
}}
.pf-model-lic {{
    max-width: 58%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    text-align: right;
}}

/* ==================== Empty States & Semantic Callouts ==================== */
.pf-empty {{
    padding: var(--space-2xl) var(--space-xl);
    border-radius: var(--radius-md);
    border: 1px dashed rgba(148, 163, 184, 0.28);
    background: rgba(15, 23, 42, 0.55);
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
}}
.pf-empty-ic {{
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(124, 58, 237, 0.14);
    border: 1px solid rgba(167, 139, 250, 0.30);
    color: var(--color-primary-bright);
    margin-bottom: 4px;
}}
.pf-empty-title {{
    font-size: 0.94rem;
    font-weight: 600;
    color: #F8FAFC;
}}
.pf-empty-desc {{
    font-size: 0.82rem;
    color: var(--color-muted-foreground);
    max-width: 440px;
    line-height: 1.5;
}}
.pf-empty-hint {{
    margin-top: 4px;
    font-size: 0.76rem;
    color: var(--color-accent-bright);
    font-family: 'Cascadia Code', Consolas, monospace;
}}

.pf-callout {{
    display: flex;
    align-items: flex-start;
    gap: var(--space-md);
    padding: var(--space-lg) var(--space-xl);
    border-radius: var(--radius-md);
    font-size: 0.83rem;
    line-height: 1.5;
    margin: var(--space-md) 0;
}}
.pf-callout-ic {{ flex-shrink: 0; margin-top: 2px; }}
.pf-callout-info {{
    background: rgba(8, 145, 178, 0.12);
    border: 1px solid rgba(34, 211, 238, 0.30);
    color: #E0F2FE;
}}
.pf-callout-info .pf-callout-ic {{ color: var(--color-accent-bright); }}
.pf-callout-success {{
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(74, 222, 128, 0.32);
    color: #DCFCE7;
}}
.pf-callout-success .pf-callout-ic {{ color: var(--color-emerald); }}
.pf-callout-warning {{
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(251, 191, 36, 0.34);
    color: #FEF3C7;
}}
.pf-callout-warning .pf-callout-ic {{ color: var(--color-amber); }}
.pf-callout-error {{
    background: rgba(220, 38, 38, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.42);
    color: #FEE2E2;
}}
.pf-callout-error .pf-callout-ic {{ color: #F87171; }}

/* ==================== Buttons, Inputs & Alignment Helpers ==================== */
button.primary {{
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 4px 16px rgba(124, 58, 237, 0.34) !important;
    transition: background-color var(--transition-fast), box-shadow var(--transition-fast), border-color var(--transition-fast) !important;
}}
button.primary:hover {{
    box-shadow: 0 6px 22px rgba(124, 58, 237, 0.50) !important;
}}
button.secondary {{
    transition: background-color var(--transition-fast), border-color var(--transition-fast), color var(--transition-fast) !important;
}}
button.secondary:hover {{
    border-color: rgba(34, 211, 238, 0.45) !important;
}}

.pf-align-row {{
    align-items: center !important;
}}
.pf-align-row button {{
    height: 44px !important;
    min-width: 96px !important;
}}
.pf-no-timer .meta-text, .pf-no-timer .eta-bar {{
    display: none !important;
}}
.pf-chip {{
    flex-wrap: wrap !important;
    gap: 6px !important;
}}
.pf-chip button {{
    font-size: 0.78rem !important;
    padding: 6px 12px !important;
    border-radius: 999px !important;
    min-width: 96px !important;
    white-space: nowrap !important;
}}
.pf-action-card button {{
    height: 48px !important;
    font-weight: 600 !important;
    border-radius: var(--radius-md) !important;
    text-align: center !important;
    justify-content: center !important;
    white-space: nowrap !important;
}}
.pf-action-sub button {{
    min-height: 36px !important;
    border-radius: 8px !important;
}}

textarea, input[type="text"], input[type="number"] {{
    transition: border-color var(--transition-fast), box-shadow var(--transition-fast) !important;
}}
textarea:focus, input[type="text"]:focus, input[type="number"]:focus {{
    box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.24) !important;
}}

/* Canvas Gallery & Status / Metadata Cards */
.pf-canvas-gallery {{
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--color-border) !important;
    background: #0B1120 !important;
    overflow: hidden;
}}
.pf-canvas-gallery .thumbnail-item {{
    border-radius: 8px !important;
    border: 1px solid var(--color-border) !important;
    transition: border-color var(--transition-fast) !important;
}}
.pf-canvas-gallery .thumbnail-item:hover {{
    border-color: var(--color-accent-bright) !important;
}}

.pf-status-bar {{
    padding: 10px 14px;
    border-radius: var(--radius-md);
    background: #111827;
    border: 1px solid var(--color-border);
    font-size: 0.85rem;
    color: #E2E8F0;
    font-variant-numeric: tabular-nums;
}}
.pf-meta-card {{
    background: #131B2E;
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    padding: var(--space-xl);
    font-size: 0.84rem;
    line-height: 1.55;
    color: #E2E8F0;
}}
.pf-meta-card code {{
    background: #0B1120;
    padding: 2px 6px;
    border-radius: 5px;
    font-size: 0.78rem;
    color: #A5F3FC;
}}

.progress-bar {{
    background: linear-gradient(90deg, #7C3AED 0%, #0891B2 60%, #22D3EE 100%) !important;
}}
.accordion > .label-wrap {{
    font-weight: 600 !important;
    color: #F1F5F9 !important;
}}

/* Respect OS reduced-motion preference (MASTER.md checklist) */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }}
}}
"""
