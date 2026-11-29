"""Obsidian Violet-Indigo dark studio theme, custom CSS, and HTML micro-components.

100% local — uses zero external CDNs or remote fonts so PixelForge renders
identically offline and online.
"""
from __future__ import annotations

import html
import gradio as gr


# --------------------------------------------------------------------------- #
# Inline crisp SVG icons (Lucide-inspired, 100% offline)
# --------------------------------------------------------------------------- #
SVG_LOGO = """
<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="pfGrad" x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#8b5cf6"/>
      <stop offset="55%" stop-color="#6366f1"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
  </defs>
  <rect width="32" height="32" rx="9" fill="url(#pfGrad)"/>
  <path d="M9.5 11.5L16 7.5L22.5 11.5V19.5L16 23.5L9.5 19.5V11.5Z" stroke="white" stroke-width="1.8" stroke-linejoin="round" fill="rgba(255,255,255,0.12)"/>
  <circle cx="16" cy="15.5" r="2.7" fill="white"/>
</svg>
"""

SVG_GPU = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>'
SVG_SPARK = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>'
SVG_LAYERS = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>'
SVG_IMAGE = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>'
SVG_DISK = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>'
SVG_SHIELD = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>'


def esc(val) -> str:
    return html.escape(str(val))


def section_header(title: str, subtitle: str, badge: str = "") -> str:
    badge_html = f"<span class='pf-pill pf-pill-violet'>{esc(badge)}</span>" if badge else ""
    return (
        "<div class='pf-section-head'>"
        "<div>"
        f"<div class='pf-section-title'>{esc(title)} {badge_html}</div>"
        f"<div class='pf-section-sub'>{esc(subtitle)}</div>"
        "</div>"
        "</div>"
    )


def build_studio_theme() -> gr.themes.Base:
    """Custom dark charcoal + violet/indigo Gradio 6 theme (locked dark tokens)."""
    sans = gr.themes.Font("Segoe UI Variable")
    mono = gr.themes.Font("Cascadia Code")
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        font=[sans, "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
        font_mono=[mono, "Consolas", "ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
    )
    # Lock BOTH standard and *_dark tokens to dark obsidian studio surfaces so
    # the app is always a consistent dark desktop studio regardless of OS theme.
    dark_tokens = dict(
        body_background_fill="#09090f",
        body_background_fill_dark="#09090f",
        body_text_color="#eef0f8",
        body_text_color_dark="#eef0f8",
        body_text_color_subdued="#969db8",
        body_text_color_subdued_dark="#969db8",
        background_fill_primary="#11121b",
        background_fill_primary_dark="#11121b",
        background_fill_secondary="#161824",
        background_fill_secondary_dark="#161824",
        block_background_fill="#12131d",
        block_background_fill_dark="#12131d",
        block_border_color="#24273b",
        block_border_color_dark="#24273b",
        block_border_width="1px",
        block_label_background_fill="#181a28",
        block_label_background_fill_dark="#181a28",
        block_label_text_color="#c6cbe0",
        block_label_text_color_dark="#c6cbe0",
        block_title_text_color="#eef0f8",
        block_title_text_color_dark="#eef0f8",
        block_shadow="0 6px 24px rgba(0, 0, 0, 0.32)",
        block_shadow_dark="0 6px 24px rgba(0, 0, 0, 0.32)",
        panel_background_fill="#12131d",
        panel_background_fill_dark="#12131d",
        panel_border_color="#24273b",
        panel_border_color_dark="#24273b",
        border_color_primary="#26293f",
        border_color_primary_dark="#26293f",
        border_color_accent="#6366f1",
        border_color_accent_dark="#6366f1",
        input_background_fill="#181a27",
        input_background_fill_dark="#181a27",
        input_background_fill_focus="#1d2030",
        input_background_fill_focus_dark="#1d2030",
        input_border_color="#2a2e45",
        input_border_color_dark="#2a2e45",
        input_border_color_focus="#8b5cf6",
        input_border_color_focus_dark="#8b5cf6",
        input_placeholder_color="#676e8c",
        input_placeholder_color_dark="#676e8c",
        button_primary_background_fill="linear-gradient(135deg, #7c3aed 0%, #6366f1 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #7c3aed 0%, #6366f1 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #8b5cf6 0%, #7579f7 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #8b5cf6 0%, #7579f7 100%)",
        button_primary_border_color="#8b5cf6",
        button_primary_border_color_dark="#8b5cf6",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#191b29",
        button_secondary_background_fill_dark="#191b29",
        button_secondary_background_fill_hover="#23263a",
        button_secondary_background_fill_hover_dark="#23263a",
        button_secondary_border_color="#2d314a",
        button_secondary_border_color_dark="#2d314a",
        button_secondary_text_color="#e2e5f3",
        button_secondary_text_color_dark="#e2e5f3",
        button_cancel_background_fill="rgba(244, 63, 94, 0.14)",
        button_cancel_background_fill_dark="rgba(244, 63, 94, 0.14)",
        button_cancel_background_fill_hover="rgba(244, 63, 94, 0.25)",
        button_cancel_background_fill_hover_dark="rgba(244, 63, 94, 0.25)",
        button_cancel_border_color="rgba(244, 63, 94, 0.45)",
        button_cancel_border_color_dark="rgba(244, 63, 94, 0.45)",
        button_cancel_text_color="#fda4af",
        button_cancel_text_color_dark="#fda4af",
        checkbox_background_color="#181a27",
        checkbox_background_color_dark="#181a27",
        checkbox_background_color_selected="#7c3aed",
        checkbox_background_color_selected_dark="#7c3aed",
        checkbox_border_color="#343854",
        checkbox_border_color_dark="#343854",
        checkbox_border_color_selected="#8b5cf6",
        checkbox_border_color_selected_dark="#8b5cf6",
        slider_color="#8b5cf6",
        slider_color_dark="#8b5cf6",
        table_even_background_fill="#131521",
        table_even_background_fill_dark="#131521",
        table_odd_background_fill="#161826",
        table_odd_background_fill_dark="#161826",
        table_row_focus="#22253a",
        table_row_focus_dark="#22253a",
        code_background_fill="#0e1018",
        code_background_fill_dark="#0e1018",
        color_accent="#8b5cf6",
        color_accent_soft="rgba(139, 92, 246, 0.16)",
        color_accent_soft_dark="rgba(139, 92, 246, 0.16)",
        shadow_drop="0 4px 16px rgba(0, 0, 0, 0.35)",
        shadow_drop_lg="0 12px 32px rgba(0, 0, 0, 0.48)",
    )
    return theme.set(**dark_tokens)


FORCE_DARK_JS = """
() => {
  document.documentElement.classList.add('dark');
  document.body.classList.add('dark');
}
"""


STUDIO_CSS = """
/* ==================== Global Obsidian Studio Shell ==================== */
:root, .dark {
    color-scheme: dark;
    --pf-bg: #09090f;
    --pf-surface: #12131d;
    --pf-surface-2: #171926;
    --pf-surface-hover: #1e2133;
    --pf-border: #25283d;
    --pf-border-glow: rgba(139, 92, 246, 0.5);
    --pf-violet: #8b5cf6;
    --pf-indigo: #6366f1;
    --pf-text: #eef0f8;
    --pf-muted: #949bb8;
    --pf-emerald: #10b981;
    --pf-amber: #f59e0b;
    --pf-rose: #f43f5e;
}

body, .gradio-container {
    background:
        radial-gradient(1100px 420px at 12% -8%, rgba(124, 58, 237, 0.16), transparent 62%),
        radial-gradient(900px 380px at 88% -10%, rgba(99, 102, 241, 0.12), transparent 60%),
        var(--pf-bg) !important;
    color: var(--pf-text) !important;
    min-height: 100vh;
}

.gradio-container {
    max-width: 1480px !important;
    margin: 0 auto !important;
    padding: 14px 22px 28px 22px !important;
}

footer, .built-with { display: none !important; }

/* Custom subtle scrollbars */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #0c0d14; }
::-webkit-scrollbar-thumb { background: #292d45; border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: #41466b; }

/* ==================== Top Studio Brand Bar ==================== */
.pf-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    padding: 14px 20px;
    margin-bottom: 14px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(20, 22, 34, 0.96), rgba(16, 17, 27, 0.96));
    border: 1px solid rgba(139, 92, 246, 0.24);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}
.pf-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}
.pf-brand-title {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #f8f9ff;
    display: flex;
    align-items: center;
    gap: 8px;
}
.pf-brand-sub {
    font-size: 0.8rem;
    color: var(--pf-muted);
    margin-top: 1px;
}
.pf-topbar-badges {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

/* ==================== Pills & Badges ==================== */
.pf-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    border: 1px solid var(--pf-border);
    background: var(--pf-surface-2);
    color: #d6daf0;
    white-space: nowrap;
}
.pf-pill-violet {
    background: rgba(139, 92, 246, 0.16);
    border-color: rgba(139, 92, 246, 0.42);
    color: #c4b5fd;
}
.pf-pill-indigo {
    background: rgba(99, 102, 241, 0.16);
    border-color: rgba(99, 102, 241, 0.42);
    color: #a5b4fc;
}
.pf-pill-emerald {
    background: rgba(16, 185, 129, 0.14);
    border-color: rgba(16, 185, 129, 0.38);
    color: #6ee7b7;
}
.pf-pill-amber {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.38);
    color: #fcd34d;
}
.pf-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--pf-emerald);
    box-shadow: 0 0 8px var(--pf-emerald);
}

/* ==================== Studio Tab Navigation ==================== */
.pf-main-tabs > .tab-nav {
    background: rgba(17, 19, 29, 0.92) !important;
    border: 1px solid var(--pf-border) !important;
    border-radius: 12px !important;
    padding: 5px !important;
    margin-bottom: 16px !important;
    gap: 4px !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
}
.pf-main-tabs > .tab-nav > button {
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    padding: 9px 16px !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: #9ba2be !important;
    background: transparent !important;
    transition: all 180ms ease !important;
}
.pf-main-tabs > .tab-nav > button:hover {
    color: #f1f3fb !important;
    background: rgba(139, 92, 246, 0.1) !important;
}
.pf-main-tabs > .tab-nav > button.selected {
    color: #ffffff !important;
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.32), rgba(99, 102, 241, 0.24)) !important;
    border-color: rgba(139, 92, 246, 0.55) !important;
    box-shadow: 0 2px 12px rgba(124, 58, 237, 0.22) !important;
}
.pf-main-tabs > .tab-nav > button.selected::after { display: none !important; }
@media (max-width: 1120px) {
    .pf-main-tabs > .tab-nav > button {
        padding: 8px 10px !important;
        font-size: 0.81rem !important;
    }
}

/* Flush vertical alignment for Dropdown + Action Button rows */
.pf-align-row {
    align-items: center !important;
}
.pf-align-row button {
    height: 44px !important;
    min-width: 92px !important;
}
.pf-no-timer .meta-text, .pf-no-timer .eta-bar {
    display: none !important;
}

/* ==================== Cards, Panels & Sections ==================== */
.pf-panel {
    background: var(--pf-surface) !important;
    border: 1px solid var(--pf-border) !important;
    border-radius: 14px !important;
    padding: 16px !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32) !important;
}
.pf-section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(38, 41, 63, 0.85);
}
.pf-section-title {
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #f4f6fd;
    display: flex;
    align-items: center;
    gap: 8px;
}
.pf-section-sub {
    font-size: 0.82rem;
    color: var(--pf-muted);
    margin-top: 2px;
}

/* ==================== Dashboard Hero & KPI Cards ==================== */
.pf-hero {
    position: relative;
    overflow: hidden;
    padding: 24px 26px;
    border-radius: 16px;
    background:
        radial-gradient(620px 220px at 95% 10%, rgba(139, 92, 246, 0.24), transparent 70%),
        linear-gradient(135deg, #141524 0%, #10121d 100%);
    border: 1px solid rgba(139, 92, 246, 0.28);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.38);
    margin-bottom: 14px;
}
.pf-hero h2 {
    margin: 0 0 6px 0;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #ffffff;
}
.pf-hero p {
    margin: 0;
    font-size: 0.92rem;
    color: #a9b0cb;
    max-width: 780px;
    line-height: 1.5;
}

.pf-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 6px 0 14px 0;
}
@media (max-width: 1024px) {
    .pf-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 600px) {
    .pf-kpi-grid { grid-template-columns: 1fr; }
}
.pf-kpi {
    background: var(--pf-surface);
    border: 1px solid var(--pf-border);
    border-radius: 13px;
    padding: 15px 16px;
    transition: border-color 180ms ease, transform 180ms ease, box-shadow 180ms ease;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.26);
}
.pf-kpi:hover {
    border-color: rgba(139, 92, 246, 0.45);
    transform: translateY(-2px);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.38);
}
.pf-kpi-label {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--pf-muted);
    margin-bottom: 8px;
}
.pf-kpi-label svg { color: #a78bfa; }
.pf-kpi-value {
    font-size: 1.22rem;
    font-weight: 700;
    color: #f8f9ff;
    letter-spacing: -0.02em;
    line-height: 1.25;
}
.pf-kpi-sub {
    font-size: 0.78rem;
    color: #8890ae;
    margin-top: 5px;
    font-family: 'Cascadia Code', Consolas, monospace;
}
.pf-bar {
    height: 6px;
    border-radius: 99px;
    background: #1f2235;
    margin-top: 9px;
    overflow: hidden;
}
.pf-bar-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #7c3aed, #6366f1, #38bdf8);
    transition: width 350ms ease;
}

/* ==================== Model Cards Grid ==================== */
.pf-model-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
@media (max-width: 1100px) {
    .pf-model-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 680px) {
    .pf-model-grid { grid-template-columns: 1fr; }
}
.pf-model-card {
    background: linear-gradient(180deg, #151724 0%, #11131e 100%);
    border: 1px solid var(--pf-border);
    border-radius: 13px;
    padding: 15px 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
    transition: border-color 180ms ease, transform 180ms ease, box-shadow 180ms ease;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
}
.pf-model-card:hover {
    border-color: rgba(139, 92, 246, 0.5);
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.4);
}
.pf-model-card.is-downloaded {
    border-color: rgba(16, 185, 129, 0.34);
}
.pf-model-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
}
.pf-model-name {
    font-size: 0.96rem;
    font-weight: 700;
    color: #f4f6fd;
    line-height: 1.3;
}
.pf-model-key {
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 0.74rem;
    color: #8f96b4;
    margin-top: 2px;
}
.pf-model-desc {
    font-size: 0.81rem;
    color: #a2a9c4;
    line-height: 1.45;
}
.pf-model-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: nowrap;
    padding-top: 8px;
    border-top: 1px solid rgba(38, 41, 63, 0.75);
    font-size: 0.76rem;
    color: #8f97b5;
}
.pf-model-lic {
    max-width: 60%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    text-align: right;
}

/* ==================== Buttons, Inputs & Micro-interactions ==================== */
button.primary {
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.32) !important;
    transition: transform 150ms ease, box-shadow 150ms ease, filter 150ms ease !important;
}
button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 9px 26px rgba(124, 58, 237, 0.48) !important;
}
button.secondary {
    transition: background-color 150ms ease, border-color 150ms ease, transform 150ms ease !important;
}
button.secondary:hover {
    border-color: rgba(139, 92, 246, 0.45) !important;
    transform: translateY(-1px) !important;
}
.pf-chip {
    flex-wrap: wrap !important;
    gap: 6px !important;
}
.pf-chip button {
    font-size: 0.78rem !important;
    padding: 6px 11px !important;
    border-radius: 999px !important;
    min-width: 110px !important;
}
.pf-action-card button {
    min-height: 50px !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    text-align: center !important;
    justify-content: center !important;
}

/* Prompt & textarea polish */
textarea, input[type="text"], input[type="number"] {
    transition: border-color 160ms ease, box-shadow 160ms ease !important;
}
textarea:focus, input[type="text"]:focus, input[type="number"]:focus {
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.18) !important;
}

/* Output Canvas / Gallery polish */
.pf-canvas-gallery {
    border-radius: 14px !important;
    border: 1px solid rgba(139, 92, 246, 0.25) !important;
    background: #0d0e16 !important;
    overflow: hidden;
}
.pf-canvas-gallery .thumbnail-item {
    border-radius: 10px !important;
    border: 1px solid #26293f !important;
    transition: transform 180ms ease, border-color 180ms ease !important;
}
.pf-canvas-gallery .thumbnail-item:hover {
    border-color: #8b5cf6 !important;
    transform: scale(1.015);
}

/* Status Banner Box */
.pf-status-bar {
    padding: 10px 14px;
    border-radius: 10px;
    background: #151725;
    border: 1px solid #262a42;
    font-size: 0.86rem;
    color: #d6daf0;
}

/* Info Callout */
.pf-callout {
    padding: 12px 15px;
    border-radius: 11px;
    background: rgba(99, 102, 241, 0.09);
    border: 1px solid rgba(99, 102, 241, 0.28);
    font-size: 0.84rem;
    color: #c5cbe6;
    line-height: 1.5;
    margin-bottom: 10px;
}

/* Metadata Detail Card */
.pf-meta-card {
    background: #141623;
    border: 1px solid #25283d;
    border-radius: 12px;
    padding: 14px 16px;
    font-size: 0.84rem;
    line-height: 1.55;
    color: #d6daf0;
}
.pf-meta-card code {
    background: #0d0e16;
    padding: 2px 6px;
    border-radius: 5px;
    font-size: 0.79rem;
    color: #c4b5fd;
}

/* Progress bar styling */
.progress-bar {
    background: linear-gradient(90deg, #7c3aed, #6366f1) !important;
}

/* Accordion headers */
.accordion > .label-wrap {
    font-weight: 600 !important;
    color: #dde1f4 !important;
}
"""
