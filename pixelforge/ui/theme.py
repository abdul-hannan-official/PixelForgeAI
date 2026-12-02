"""PixelForge AI Design System — UI UX Pro Max × macOS Dual-Mode Glassmorphism.

Visual DNA inspired directly by the UI UX Pro Max web interface & macOS glass:
- Signature dual-orb ambient aurora background (Royal Blue left + Warm Sunset Orange right)
  in BOTH Dark Mode (#060913) and Light Mode (#F6F8FC)
- Floating macOS translucent pill navbar with live Sun/Moon Dark & Light switcher
- Frosted glass surfaces (`backdrop-filter: blur(24px) saturate(170%)`), crisp hairline borders,
  specular top-edge highlights, and soft-blue feature tag pills
- Signature Blue -> Warm Orange gradient hero display typography + JetBrains Mono telemetry
- 1.5px stroke inline vector SVGs (zero emojis), WCAG >= 4.5:1 contrast, reduced-motion safe
"""
from __future__ import annotations

import html
import urllib.parse

import gradio as gr


# --------------------------------------------------------------------------- #
# Crisp 1.5px-stroke Vector SVG Icon Set (100% offline, zero emojis)
# --------------------------------------------------------------------------- #
SVG_LOGO = """
<svg width="28" height="28" viewBox="0 0 34 34" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="pfBrandGrad" x1="0" y1="0" x2="34" y2="34" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#2563EB"/>
      <stop offset="55%" stop-color="#6366F1"/>
      <stop offset="100%" stop-color="#F97316"/>
    </linearGradient>
  </defs>
  <rect width="34" height="34" rx="17" fill="url(#pfBrandGrad)"/>
  <path d="M10.5 12.5L17 8.5L23.5 12.5V20.5L17 24.5L10.5 20.5V12.5Z" stroke="#FFFFFF" stroke-width="1.5" stroke-linejoin="round" fill="rgba(255,255,255,0.15)"/>
  <path d="M17 8.5V16.5M17 16.5L23.5 12.5M17 16.5L10.5 12.5" stroke="rgba(255,255,255,0.75)" stroke-width="1.25" stroke-linecap="round"/>
  <circle cx="17" cy="16.5" r="2.3" fill="#FFFFFF"/>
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
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
    "moon": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
}


def svg_icon(name: str, size: int = 16, cls: str = "") -> str:
    body = _ICON_PATHS.get(name, _ICON_PATHS["info"])
    c = f' class="{cls}"' if cls else ""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true"{c}>{body}</svg>'
    )


def _svg_data_uri(name: str) -> str:
    body = _ICON_PATHS[name]
    raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" '
        'fill="none" stroke="black" stroke-width="1.55" stroke-linecap="round" '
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
SVG_SUN = svg_icon("sun", 15, "pf-ic-sun")
SVG_MOON = svg_icon("moon", 15, "pf-ic-moon")


def esc(val) -> str:
    return html.escape(str(val))


def section_header(
    title: str,
    subtitle: str = "",
    badge: str = "",
    icon: str = "",
    badge_tone: str = "blue",
) -> str:
    ic_html = f"<span class='pf-section-ic'>{svg_icon(icon, 16)}</span>" if icon else ""
    tone_cls = {
        "blue": "pf-pill-blue",
        "cyan": "pf-pill-cyan",
        "violet": "pf-pill-violet",
        "emerald": "pf-pill-emerald",
        "amber": "pf-pill-amber",
    }.get(badge_tone, "pf-pill-blue")
    badge_html = f"<span class='pf-pill {tone_cls}'>{esc(badge)}</span>" if badge else ""
    sub_html = f"<div class='pf-section-sub'>{esc(subtitle)}</div>" if subtitle else ""
    return (
        "<div class='pf-section-head'>"
        "  <div class='pf-section-head-main'>"
        f"    {ic_html}"
        "    <div class='pf-section-copy'>"
        f"      <div class='pf-section-title'>{esc(title)}</div>"
        f"      {sub_html}"
        "    </div>"
        "  </div>"
        f"  {badge_html}"
        "</div>"
    )


def empty_state(icon: str, title: str, description: str = "", hint: str = "") -> str:
    desc_html = f"<div class='pf-empty-desc'>{esc(description)}</div>" if description else ""
    hint_html = f"<div class='pf-empty-hint'>{esc(hint)}</div>" if hint else ""
    return (
        "<div class='pf-empty'>"
        f"  <div class='pf-empty-ic'>{svg_icon(icon, 22)}</div>"
        f"  <div class='pf-empty-title'>{esc(title)}</div>"
        f"  {desc_html}"
        f"  {hint_html}"
        "</div>"
    )


def status_callout(tone: str, title: str, body: str, icon: str = "") -> str:
    role = "alert" if tone == "error" else "status"
    ic_name = icon or {"success": "check", "error": "alert", "warning": "alert", "info": "info"}.get(tone, "info")
    return (
        f"<div class='pf-callout pf-callout-{tone}' role='{role}' aria-live='polite'>"
        f"  <span class='pf-callout-ic'>{svg_icon(ic_name, 15)}</span>"
        f"  <div><b>{esc(title)}</b> — {esc(body)}</div>"
        "</div>"
    )


def build_studio_theme() -> gr.themes.Base:
    """Gradio 6 Dual-Mode (Light + Dark) UI UX Pro Max × macOS Glassmorphism theme."""
    sans = gr.themes.Font("Plus Jakarta Sans")
    mono = gr.themes.Font("JetBrains Mono")
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        font=[sans, "Inter", "-apple-system", "BlinkMacSystemFont", "Segoe UI Variable", "Segoe UI", "sans-serif"],
        font_mono=[mono, "Cascadia Code", "Consolas", "ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_sm,
        text_size=gr.themes.sizes.text_sm,
    )
    tokens = dict(
        # ---- Light Mode (UI UX Pro Max Light Frosted Glass) ----
        body_background_fill="#F6F8FC",
        body_text_color="#0F172A",
        body_text_color_subdued="#475569",
        background_fill_primary="rgba(255, 255, 255, 0.80)",
        background_fill_secondary="rgba(248, 250, 252, 0.74)",
        block_background_fill="rgba(255, 255, 255, 0.76)",
        block_border_color="rgba(15, 23, 42, 0.08)",
        block_border_width="1px",
        block_label_background_fill="rgba(241, 245, 249, 0.86)",
        block_label_text_color="#334155",
        block_title_text_color="#0F172A",
        block_shadow="0 10px 30px rgba(15, 23, 42, 0.06)",
        panel_background_fill="rgba(255, 255, 255, 0.76)",
        panel_border_color="rgba(15, 23, 42, 0.08)",
        border_color_primary="rgba(15, 23, 42, 0.10)",
        border_color_accent="#2563EB",
        input_background_fill="rgba(255, 255, 255, 0.90)",
        input_background_fill_focus="#FFFFFF",
        input_border_color="rgba(15, 23, 42, 0.12)",
        input_border_color_focus="#2563EB",
        input_placeholder_color="#64748B",
        button_primary_background_fill="linear-gradient(180deg, #3B82F6 0%, #2563EB 100%)",
        button_primary_background_fill_hover="linear-gradient(180deg, #60A5FA 0%, #2563EB 100%)",
        button_primary_border_color="rgba(37, 99, 235, 0.65)",
        button_primary_text_color="#FFFFFF",
        button_secondary_background_fill="rgba(255, 255, 255, 0.86)",
        button_secondary_background_fill_hover="#FFFFFF",
        button_secondary_border_color="rgba(15, 23, 42, 0.10)",
        button_secondary_text_color="#0F172A",
        button_cancel_background_fill="rgba(239, 68, 68, 0.10)",
        button_cancel_background_fill_hover="rgba(239, 68, 68, 0.18)",
        button_cancel_border_color="rgba(239, 68, 68, 0.34)",
        button_cancel_text_color="#B91C1C",
        checkbox_background_color="rgba(255, 255, 255, 0.92)",
        checkbox_background_color_selected="#2563EB",
        checkbox_border_color="rgba(15, 23, 42, 0.24)",
        checkbox_border_color_selected="#2563EB",
        slider_color="#2563EB",
        table_even_background_fill="rgba(248, 250, 252, 0.72)",
        table_odd_background_fill="rgba(255, 255, 255, 0.88)",
        table_row_focus="rgba(37, 99, 235, 0.08)",
        code_background_fill="#0F172A",
        color_accent="#2563EB",
        color_accent_soft="rgba(37, 99, 235, 0.12)",

        # ---- Dark Mode (UI UX Pro Max Dark Aurora Glass) ----
        body_background_fill_dark="#060913",
        body_text_color_dark="#F8FAFC",
        body_text_color_subdued_dark="#94A3B8",
        background_fill_primary_dark="rgba(17, 24, 39, 0.62)",
        background_fill_secondary_dark="rgba(15, 23, 42, 0.52)",
        block_background_fill_dark="rgba(17, 24, 39, 0.56)",
        block_border_color_dark="rgba(255, 255, 255, 0.11)",
        block_label_background_fill_dark="rgba(30, 41, 59, 0.72)",
        block_label_text_color_dark="#CBD5E1",
        block_title_text_color_dark="#F8FAFC",
        block_shadow_dark="0 14px 38px rgba(2, 6, 23, 0.50)",
        panel_background_fill_dark="rgba(17, 24, 39, 0.56)",
        panel_border_color_dark="rgba(255, 255, 255, 0.11)",
        border_color_primary_dark="rgba(255, 255, 255, 0.11)",
        border_color_accent_dark="#3B82F6",
        input_background_fill_dark="rgba(10, 15, 29, 0.72)",
        input_background_fill_focus_dark="rgba(15, 23, 42, 0.90)",
        input_border_color_dark="rgba(255, 255, 255, 0.12)",
        input_border_color_focus_dark="#60A5FA",
        input_placeholder_color_dark="#64748B",
        button_primary_background_fill_dark="linear-gradient(180deg, #3B82F6 0%, #2563EB 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(180deg, #60A5FA 0%, #3B82F6 100%)",
        button_primary_border_color_dark="rgba(96, 165, 250, 0.55)",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill_dark="rgba(255, 255, 255, 0.06)",
        button_secondary_background_fill_hover_dark="rgba(255, 255, 255, 0.12)",
        button_secondary_border_color_dark="rgba(255, 255, 255, 0.13)",
        button_secondary_text_color_dark="#F1F5F9",
        button_cancel_background_fill_dark="rgba(239, 68, 68, 0.14)",
        button_cancel_background_fill_hover_dark="rgba(239, 68, 68, 0.24)",
        button_cancel_border_color_dark="rgba(248, 113, 113, 0.40)",
        button_cancel_text_color_dark="#FECACA",
        checkbox_background_color_dark="rgba(10, 15, 29, 0.78)",
        checkbox_background_color_selected_dark="#3B82F6",
        checkbox_border_color_dark="rgba(255, 255, 255, 0.24)",
        checkbox_border_color_selected_dark="#60A5FA",
        slider_color_dark="#3B82F6",
        table_even_background_fill_dark="rgba(15, 23, 42, 0.48)",
        table_odd_background_fill_dark="rgba(30, 41, 59, 0.36)",
        table_row_focus_dark="rgba(59, 130, 246, 0.16)",
        code_background_fill_dark="#060913",
        color_accent_soft_dark="rgba(59, 130, 246, 0.18)",
        shadow_drop="0 8px 24px rgba(2, 6, 23, 0.16)",
        shadow_drop_lg="0 16px 42px rgba(2, 6, 23, 0.30)",
    )
    return theme.set(**tokens)


# Live Dark / Light Mode controller (persisted in localStorage, instant flip)
THEME_TOGGLE_JS = """
() => {
  const applyMode = (mode) => {
    const isDark = mode !== 'light';
    document.documentElement.classList.toggle('dark', isDark);
    document.body.classList.toggle('dark', isDark);
    document.documentElement.classList.toggle('pf-light', !isDark);
    document.body.classList.toggle('pf-light', !isDark);
    const btn = document.getElementById('pf-theme-toggle');
    if (btn) {
      btn.setAttribute('aria-pressed', String(!isDark));
      btn.setAttribute('title', isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode');
    }
  };
  let saved = 'dark';
  try { saved = localStorage.getItem('pf-theme') || 'dark'; } catch (e) {}
  applyMode(saved);
  if (!window.__pfThemeBound) {
    window.__pfThemeBound = true;
    document.addEventListener('click', (ev) => {
      const btn = ev.target && ev.target.closest ? ev.target.closest('#pf-theme-toggle') : null;
      if (!btn) return;
      const next = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
      try { localStorage.setItem('pf-theme', next); } catch (e) {}
      applyMode(next);
    });
  }
}
"""

FORCE_DARK_JS = THEME_TOGGLE_JS


_TAB_ICON_CSS = "\n".join(
    f""".pf-main-tabs [role="tablist"] > button[role="tab"]:nth-of-type({idx})::before {{
    content: "";
    display: inline-block;
    width: 14px;
    height: 14px;
    margin-right: 6px;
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
/* ==================== UI UX Pro Max × macOS Dual-Mode Glassmorphism ==================== */
:root {{
    /* Light Mode — Frosted White Glass over Soft Blue + Warm Peach Aurora Orbs */
    color-scheme: light;
    --pf-canvas: #F6F8FC;
    --pf-bg-mesh:
        radial-gradient(680px 460px at 26% 18%, rgba(59, 130, 246, 0.24), transparent 64%),
        radial-gradient(620px 440px at 74% 22%, rgba(251, 146, 60, 0.22), transparent 64%),
        radial-gradient(560px 380px at 50% 94%, rgba(99, 102, 241, 0.12), transparent 66%),
        #F6F8FC;
    --pf-glass: rgba(255, 255, 255, 0.74);
    --pf-glass-strong: rgba(255, 255, 255, 0.86);
    --pf-glass-hover: rgba(255, 255, 255, 0.94);
    --pf-glass-subtle: rgba(255, 255, 255, 0.56);
    --pf-border: rgba(15, 23, 42, 0.08);
    --pf-border-hover: rgba(37, 99, 235, 0.34);
    --pf-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.95);
    --pf-shadow: 0 10px 32px rgba(15, 23, 42, 0.07), 0 2px 6px rgba(15, 23, 42, 0.04);
    --pf-shadow-hover: 0 16px 40px rgba(15, 23, 42, 0.10), 0 4px 12px rgba(37, 99, 235, 0.10);
    --pf-text: #0F172A;
    --pf-muted: #475569;
    --pf-accent: #2563EB;
    --pf-accent-bright: #3B82F6;
    --pf-accent-soft: rgba(37, 99, 235, 0.11);
    --pf-warm: #EA580C;
    --pf-cyan: #0284C7;
    --pf-emerald: #059669;
    --pf-amber: #D97706;
    --pf-bar-track: rgba(15, 23, 42, 0.08);
    --pf-code-bg: rgba(15, 23, 42, 0.06);
    --pf-code-text: #1D4ED8;
    --pf-pill-bg: rgba(255, 255, 255, 0.84);
    --pf-pill-text: #1E293B;
    --pf-pill-blue-bg: rgba(37, 99, 235, 0.11);
    --pf-pill-blue-bd: rgba(37, 99, 235, 0.26);
    --pf-pill-blue-tx: #1D4ED8;
    --pf-pill-violet-bg: rgba(99, 102, 241, 0.11);
    --pf-pill-violet-bd: rgba(99, 102, 241, 0.26);
    --pf-pill-violet-tx: #4338CA;
    --pf-pill-cyan-bg: rgba(2, 132, 199, 0.10);
    --pf-pill-cyan-bd: rgba(2, 132, 199, 0.25);
    --pf-pill-cyan-tx: #0369A1;
    --pf-pill-emerald-bg: rgba(5, 150, 105, 0.11);
    --pf-pill-emerald-bd: rgba(5, 150, 105, 0.26);
    --pf-pill-emerald-tx: #047857;
    --pf-pill-amber-bg: rgba(217, 119, 6, 0.12);
    --pf-pill-amber-bd: rgba(217, 119, 6, 0.28);
    --pf-pill-amber-tx: #B45309;
    --pf-tab-active-bg: #FFFFFF;
    --pf-tab-active-text: #0F172A;
    --pf-tab-active-shadow: 0 3px 12px rgba(15, 23, 42, 0.09), inset 0 1px 0 #FFFFFF;
    --pf-blur: blur(24px) saturate(180%);
    --pf-radius-md: 12px;
    --pf-radius-lg: 16px;
    --transition-fast: 180ms cubic-bezier(0.2, 0.8, 0.2, 1);
}}

:root.dark, .dark {{
    /* Dark Mode — Deep Midnight Glass over Iconic Royal Blue + Warm Sunset Orange Aurora Orbs */
    color-scheme: dark;
    --pf-canvas: #060913;
    --pf-bg-mesh:
        radial-gradient(640px 460px at 26% 26%, rgba(37, 99, 235, 0.44), transparent 64%),
        radial-gradient(600px 440px at 74% 30%, rgba(234, 88, 12, 0.34), transparent 62%),
        radial-gradient(560px 380px at 80% 88%, rgba(6, 182, 212, 0.16), transparent 64%),
        radial-gradient(520px 360px at 18% 88%, rgba(99, 102, 241, 0.18), transparent 66%),
        #060913;
    --pf-glass: rgba(17, 24, 39, 0.56);
    --pf-glass-strong: rgba(15, 23, 42, 0.74);
    --pf-glass-hover: rgba(30, 41, 59, 0.70);
    --pf-glass-subtle: rgba(15, 23, 42, 0.42);
    --pf-border: rgba(255, 255, 255, 0.11);
    --pf-border-hover: rgba(96, 165, 250, 0.44);
    --pf-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.14);
    --pf-shadow: 0 16px 42px rgba(2, 6, 23, 0.52), 0 2px 8px rgba(2, 6, 23, 0.30);
    --pf-shadow-hover: 0 20px 48px rgba(2, 6, 23, 0.62), 0 0 0 1px rgba(96, 165, 250, 0.18);
    --pf-text: #F8FAFC;
    --pf-muted: #94A3B8;
    --pf-accent: #3B82F6;
    --pf-accent-bright: #60A5FA;
    --pf-accent-soft: rgba(59, 130, 246, 0.16);
    --pf-warm: #FB923C;
    --pf-cyan: #38BDF8;
    --pf-emerald: #34D399;
    --pf-amber: #FBBF24;
    --pf-bar-track: rgba(255, 255, 255, 0.09);
    --pf-code-bg: rgba(6, 9, 19, 0.72);
    --pf-code-text: #93C5FD;
    --pf-pill-bg: rgba(255, 255, 255, 0.07);
    --pf-pill-text: #E2E8F0;
    --pf-pill-blue-bg: rgba(59, 130, 246, 0.16);
    --pf-pill-blue-bd: rgba(96, 165, 250, 0.34);
    --pf-pill-blue-tx: #93C5FD;
    --pf-pill-violet-bg: rgba(99, 102, 241, 0.18);
    --pf-pill-violet-bd: rgba(129, 140, 248, 0.34);
    --pf-pill-violet-tx: #C7D2FE;
    --pf-pill-cyan-bg: rgba(6, 182, 212, 0.15);
    --pf-pill-cyan-bd: rgba(56, 189, 248, 0.32);
    --pf-pill-cyan-tx: #BAE6FD;
    --pf-pill-emerald-bg: rgba(16, 185, 129, 0.15);
    --pf-pill-emerald-bd: rgba(52, 211, 153, 0.34);
    --pf-pill-emerald-tx: #A7F3D0;
    --pf-pill-amber-bg: rgba(245, 158, 11, 0.15);
    --pf-pill-amber-bd: rgba(251, 191, 36, 0.34);
    --pf-pill-amber-tx: #FDE68A;
    --pf-tab-active-bg: linear-gradient(180deg, #3B82F6 0%, #2563EB 100%);
    --pf-tab-active-text: #FFFFFF;
    --pf-tab-active-shadow: 0 4px 16px rgba(37, 99, 235, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.25);
    --pf-blur: blur(24px) saturate(170%);
}}

html, body, gradio-app, .gradio-container {{
    background: var(--pf-bg-mesh) !important;
    background-attachment: fixed !important;
    color: var(--pf-text) !important;
    min-height: 100vh;
    font-feature-settings: "cv02", "cv03", "cv04", "cv11";
    transition: color 200ms ease;
}}
.gradio-container > .main, .gradio-container .contain {{
    background: transparent !important;
    color: var(--pf-text) !important;
}}

.gradio-container,
.gradio-container > .main,
.gradio-container .contain {{
    width: 100% !important;
    max-width: 1480px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}}
.gradio-container {{
    padding: 14px 24px 36px 24px !important;
}}
@media (max-width: 900px) {{
    .gradio-container {{
        padding: 10px 14px 24px 14px !important;
    }}
}}

footer, .built-with {{ display: none !important; }}

button, a, select, input[type="checkbox"], input[type="radio"], [role="tab"], [role="button"] {{
    cursor: pointer !important;
}}
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible, [tabindex]:focus-visible {{
    outline: 2px solid var(--pf-accent) !important;
    outline-offset: 2px !important;
}}

/* Prevent dropdown text from overlapping caret arrow */
.wrap-inner input[role="listbox"], .gradio-dropdown input {{
    padding-right: 32px !important;
    text-overflow: ellipsis !important;
}}

::-webkit-scrollbar {{ width: 7px; height: 7px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: rgba(148, 163, 184, 0.32); border-radius: 99px; }}
::-webkit-scrollbar-thumb:hover {{ background: rgba(148, 163, 184, 0.52); }}

/* ==================== Floating macOS Pill Navbar (UI UX Pro Max Style) ==================== */
.pf-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
    padding: 9px 16px;
    margin-bottom: 10px;
    border-radius: 18px;
    background: var(--pf-glass-strong);
    backdrop-filter: var(--pf-blur);
    -webkit-backdrop-filter: var(--pf-blur);
    border: 1px solid var(--pf-border);
    box-shadow: var(--pf-shadow), var(--pf-highlight);
}}
.pf-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
}}
.pf-brand-title {{
    font-size: 1.00rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--pf-text);
    display: flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
}}
.pf-topbar-badges {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}}

/* Sun / Moon Theme Toggle Button */
.pf-theme-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    height: 30px;
    padding: 0 11px;
    border-radius: 999px;
    border: 1px solid var(--pf-border);
    background: var(--pf-pill-bg);
    color: var(--pf-text);
    font-size: 0.74rem;
    font-weight: 600;
    box-shadow: var(--pf-highlight);
    transition: background-color var(--transition-fast), border-color var(--transition-fast), color var(--transition-fast);
}}
.pf-theme-btn:hover {{
    border-color: var(--pf-border-hover);
    background: var(--pf-glass-hover);
}}
.dark .pf-theme-btn .pf-ic-moon {{ display: none; }}
.dark .pf-theme-btn .pf-ic-sun {{ display: inline-flex; }}
.pf-light .pf-theme-btn .pf-ic-sun {{ display: none; }}
.pf-light .pf-theme-btn .pf-ic-moon {{ display: inline-flex; }}
.dark .pf-theme-lbl-dark {{ display: none; }}
.dark .pf-theme-lbl-light {{ display: inline; }}
.pf-light .pf-theme-lbl-light {{ display: none; }}
.pf-light .pf-theme-lbl-dark {{ display: inline; }}

/* ==================== Capability Pill Strip (UI UX Pro Max Floating Row) ==================== */
.pf-cap-strip {{
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 7px;
    margin: 4px 0 14px 0;
}}
.pf-cap-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    background: var(--pf-glass);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--pf-border);
    color: var(--pf-text);
    box-shadow: var(--pf-highlight);
    white-space: nowrap;
}}
.pf-cap-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
}}

/* ==================== Signature UI UX Pro Max Studio Hero ==================== */
.pf-studio-hero {{
    text-align: center;
    padding: 16px 20px 14px 20px;
    margin-bottom: 14px;
}}
.pf-hero-wordmark {{
    display: inline-block;
    font-size: 2.25rem;
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.12;
    margin: 0 0 4px 0;
    background: linear-gradient(90deg, #3B82F6 0%, #60A5FA 48%, #FB923C 82%, #F97316 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.pf-hero-heading {{
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--pf-text);
    margin: 0 0 8px 0;
}}
.pf-hero-sub {{
    font-size: 0.87rem;
    color: var(--pf-muted);
    max-width: 640px;
    margin: 0 auto;
    line-height: 1.5;
}}

/* ==================== Semantic Glass Pills & Feature Tags ==================== */
.pf-pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    border: 1px solid var(--pf-border);
    background: var(--pf-pill-bg);
    color: var(--pf-pill-text);
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
    font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
}}
.pf-pill-blue {{ background: var(--pf-pill-blue-bg); border-color: var(--pf-pill-blue-bd); color: var(--pf-pill-blue-tx); }}
.pf-pill-violet {{ background: var(--pf-pill-violet-bg); border-color: var(--pf-pill-violet-bd); color: var(--pf-pill-violet-tx); }}
.pf-pill-cyan {{ background: var(--pf-pill-cyan-bg); border-color: var(--pf-pill-cyan-bd); color: var(--pf-pill-cyan-tx); }}
.pf-pill-emerald {{ background: var(--pf-pill-emerald-bg); border-color: var(--pf-pill-emerald-bd); color: var(--pf-pill-emerald-tx); }}
.pf-pill-amber {{ background: var(--pf-pill-amber-bg); border-color: var(--pf-pill-amber-bd); color: var(--pf-pill-amber-tx); }}
.pf-pill-solid {{
    background: linear-gradient(180deg, #3B82F6 0%, #2563EB 100%);
    border-color: rgba(96, 165, 250, 0.5);
    color: #FFFFFF;
    box-shadow: 0 2px 10px rgba(37, 99, 235, 0.35);
}}
.pf-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--pf-emerald);
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.78);
}}

/* ==================== macOS Segmented Glass Navigation Bar ==================== */
.pf-main-tabs [role="tablist"] {{
    background: var(--pf-glass) !important;
    backdrop-filter: var(--pf-blur) !important;
    -webkit-backdrop-filter: var(--pf-blur) !important;
    border: 1px solid var(--pf-border) !important;
    border-radius: 14px !important;
    padding: 5px !important;
    margin-bottom: 14px !important;
    gap: 4px !important;
    box-shadow: var(--pf-shadow), var(--pf-highlight) !important;
    display: flex !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    scrollbar-width: none !important;
}}
.pf-main-tabs [role="tablist"]::-webkit-scrollbar {{ display: none !important; }}
.pf-main-tabs [role="tablist"] > button[role="tab"] {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 7px 14px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    color: var(--pf-muted) !important;
    background: transparent !important;
    transition: background-color var(--transition-fast), color var(--transition-fast), border-color var(--transition-fast), box-shadow var(--transition-fast) !important;
}}
.pf-main-tabs [role="tablist"] > button[role="tab"]:hover {{
    color: var(--pf-text) !important;
    background: var(--pf-glass-subtle) !important;
}}
.pf-main-tabs [role="tablist"] > button[role="tab"][aria-selected="true"],
.pf-main-tabs [role="tablist"] > button[role="tab"].selected {{
    color: var(--pf-tab-active-text) !important;
    background: var(--pf-tab-active-bg) !important;
    border-color: var(--pf-border-hover) !important;
    box-shadow: var(--pf-tab-active-shadow) !important;
}}
.pf-main-tabs [role="tablist"] > button[role="tab"].selected::after {{ display: none !important; }}
.pf-main-tabs .overflow-menu {{ display: none !important; }}

{_TAB_ICON_CSS}

/* ==================== Frosted Glass Panels & Section Headers ==================== */
.pf-panel {{
    background: var(--pf-glass) !important;
    backdrop-filter: var(--pf-blur) !important;
    -webkit-backdrop-filter: var(--pf-blur) !important;
    border: 1px solid var(--pf-border) !important;
    border-radius: var(--pf-radius-lg) !important;
    padding: 18px 20px !important;
    box-shadow: var(--pf-shadow), var(--pf-highlight) !important;
}}
.pf-section-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--pf-border);
}}
.pf-section-head-main {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
}}
.pf-section-ic {{
    width: 32px;
    height: 32px;
    border-radius: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--pf-accent-soft);
    border: 1px solid var(--pf-pill-blue-bd);
    color: var(--pf-accent-bright);
    flex-shrink: 0;
}}
.pf-section-title {{
    font-size: 0.96rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--pf-text);
    white-space: nowrap;
}}
.pf-section-sub {{
    font-size: 0.77rem;
    color: var(--pf-muted);
    margin-top: 2px;
    line-height: 1.35;
}}

/* ==================== Centered UI UX Pro Max Glass Stat Cards ==================== */
.pf-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 0 0 14px 0;
}}
@media (max-width: 760px) {{
    .pf-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 460px) {{
    .pf-kpi-grid {{ grid-template-columns: 1fr; }}
}}
.pf-kpi {{
    background: var(--pf-glass);
    backdrop-filter: var(--pf-blur);
    -webkit-backdrop-filter: var(--pf-blur);
    border: 1px solid var(--pf-border);
    border-radius: var(--pf-radius-lg);
    padding: 16px 16px 14px 16px;
    text-align: center;
    box-shadow: var(--pf-shadow), var(--pf-highlight);
    transition: border-color var(--transition-fast), background-color var(--transition-fast), box-shadow var(--transition-fast);
}}
.pf-kpi:hover {{
    border-color: var(--pf-border-hover);
    background: var(--pf-glass-hover);
    box-shadow: var(--pf-shadow-hover), var(--pf-highlight);
}}
.pf-kpi-ic {{
    width: 30px;
    height: 30px;
    margin: 0 auto 8px auto;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--pf-accent-soft);
    color: var(--pf-accent-bright);
}}
.pf-kpi-value {{
    font-size: 1.32rem;
    font-weight: 800;
    color: var(--pf-accent-bright);
    letter-spacing: -0.025em;
    line-height: 1.18;
    font-variant-numeric: tabular-nums;
}}
.pf-kpi-label {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--pf-text);
    margin-top: 4px;
}}
.pf-kpi-sub {{
    font-size: 0.72rem;
    color: var(--pf-muted);
    margin-top: 4px;
    font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.pf-bar {{
    height: 4px;
    border-radius: 99px;
    background: var(--pf-bar-track);
    margin-top: 10px;
    overflow: hidden;
}}
.pf-bar-fill {{
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #3B82F6 0%, #06B6D4 100%);
    transition: width 260ms ease;
}}

/* ==================== UI UX Pro Max Style Model Cards (Blue Tag Pills) ==================== */
.pf-model-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
}}
@media (max-width: 1040px) {{
    .pf-model-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 640px) {{
    .pf-model-grid {{ grid-template-columns: 1fr; }}
}}
.pf-model-card {{
    background: var(--pf-glass-subtle);
    backdrop-filter: blur(20px) saturate(160%);
    -webkit-backdrop-filter: blur(20px) saturate(160%);
    border: 1px solid var(--pf-border);
    border-radius: 16px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 12px;
    box-shadow: var(--pf-highlight);
    transition: border-color var(--transition-fast), background-color var(--transition-fast), box-shadow var(--transition-fast);
}}
.pf-model-card:hover {{
    border-color: var(--pf-border-hover);
    background: var(--pf-glass-hover);
    box-shadow: var(--pf-shadow-hover), var(--pf-highlight);
}}
.pf-model-card.is-downloaded {{
    border-color: var(--pf-pill-emerald-bd);
}}
.pf-model-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
}}
.pf-model-name {{
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--pf-text);
    line-height: 1.25;
}}
.pf-model-key {{
    font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
    font-size: 0.71rem;
    color: var(--pf-muted);
    margin-top: 2px;
}}
.pf-model-desc {{
    font-size: 0.79rem;
    color: var(--pf-muted);
    line-height: 1.45;
    margin-top: 8px;
}}
.pf-model-tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
}}
.pf-model-meta {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-top: 10px;
    border-top: 1px solid var(--pf-border);
    font-size: 0.74rem;
    color: var(--pf-muted);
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
    padding: 28px 16px;
    border-radius: 14px;
    border: 1px dashed var(--pf-border);
    background: var(--pf-glass-subtle);
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 5px;
}}
.pf-empty-ic {{
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--pf-accent-soft);
    color: var(--pf-accent-bright);
    margin-bottom: 2px;
}}
.pf-empty-title {{ font-size: 0.92rem; font-weight: 700; color: var(--pf-text); }}
.pf-empty-desc {{ font-size: 0.79rem; color: var(--pf-muted); }}
.pf-empty-hint {{ font-size: 0.73rem; color: var(--pf-accent-bright); font-family: 'JetBrains Mono', Consolas, monospace; }}

.pf-callout {{
    display: flex;
    align-items: flex-start;
    gap: 8px;
    padding: 9px 12px;
    border-radius: 12px;
    font-size: 0.80rem;
    line-height: 1.45;
    margin: 6px 0;
    backdrop-filter: blur(14px);
}}
.pf-callout-ic {{ flex-shrink: 0; margin-top: 2px; }}
.pf-callout-info {{ background: var(--pf-pill-blue-bg); border: 1px solid var(--pf-pill-blue-bd); color: var(--pf-text); }}
.pf-callout-info .pf-callout-ic {{ color: var(--pf-accent-bright); }}
.pf-callout-success {{ background: var(--pf-pill-emerald-bg); border: 1px solid var(--pf-pill-emerald-bd); color: var(--pf-text); }}
.pf-callout-success .pf-callout-ic {{ color: var(--pf-emerald); }}
.pf-callout-warning {{ background: var(--pf-pill-amber-bg); border: 1px solid var(--pf-pill-amber-bd); color: var(--pf-text); }}
.pf-callout-warning .pf-callout-ic {{ color: var(--pf-amber); }}
.pf-callout-error {{ background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.36); color: var(--pf-text); }}
.pf-callout-error .pf-callout-ic {{ color: #EF4444; }}

/* ==================== Apple / Pro Max Buttons & Crisp 2-Column Action Tiles ==================== */
button.primary {{
    font-weight: 600 !important;
    border-radius: 12px !important;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
    transition: background-color var(--transition-fast), box-shadow var(--transition-fast), border-color var(--transition-fast) !important;
}}
button.primary:hover {{
    box-shadow: 0 10px 26px rgba(37, 99, 235, 0.50), inset 0 1px 0 rgba(255, 255, 255, 0.34) !important;
}}
button.secondary {{
    border-radius: 12px !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    box-shadow: var(--pf-highlight) !important;
    transition: background-color var(--transition-fast), border-color var(--transition-fast), box-shadow var(--transition-fast) !important;
}}
.pf-light button.secondary {{
    border-color: rgba(15, 23, 42, 0.18) !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.95) !important;
}}
button.secondary:hover {{
    border-color: var(--pf-border-hover) !important;
    box-shadow: var(--pf-shadow-hover), var(--pf-highlight) !important;
}}

.pf-align-row {{ align-items: flex-end !important; }}
.pf-align-row button {{ height: 40px !important; min-width: 78px !important; }}
.pf-no-timer .meta-text, .pf-no-timer .eta-bar {{ display: none !important; }}

.pf-chip {{ flex-wrap: wrap !important; gap: 6px !important; }}
.pf-chip button {{
    font-size: 0.74rem !important;
    padding: 4px 11px !important;
    border-radius: 999px !important;
    min-width: 70px !important;
    white-space: nowrap !important;
}}

/* Keep Quick Launch 2-column rows strictly side-by-side even at 900px width */
.pf-action-hero {{
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 8px !important;
}}
.pf-action-hero > *, .pf-action-card > * {{
    min-width: 0 !important;
    width: 100% !important;
}}
.pf-action-hero button {{
    height: 46px !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    padding: 0 10px !important;
}}
.pf-action-card {{
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 8px !important;
}}
.pf-action-card button {{
    height: 42px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    padding: 0 10px !important;
}}

textarea, input[type="text"], input[type="number"] {{
    border-radius: 10px !important;
    transition: border-color var(--transition-fast), box-shadow var(--transition-fast) !important;
}}
textarea:focus, input[type="text"]:focus, input[type="number"]:focus {{
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.22) !important;
}}

/* ==================== Artwork Gallery & Frosted Corner Pills ==================== */
.pf-canvas-gallery {{
    border-radius: 14px !important;
    border: 1px solid var(--pf-border) !important;
    background: var(--pf-glass-subtle) !important;
    overflow: hidden;
}}
.pf-canvas-gallery .grid-wrap {{
    overflow-x: hidden !important;
}}
.pf-recent-gallery .grid-container {{
    grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    gap: 8px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}}
.pf-canvas-gallery .thumbnail-item {{
    min-width: 0 !important;
    width: 100% !important;
    border-radius: 14px !important;
    border: 1px solid var(--pf-border) !important;
    overflow: hidden !important;
    box-shadow: 0 6px 18px rgba(2, 6, 23, 0.16) !important;
    transition: border-color var(--transition-fast), box-shadow var(--transition-fast) !important;
}}
.pf-canvas-gallery .thumbnail-item:hover {{
    border-color: var(--pf-border-hover) !important;
    box-shadow: 0 10px 26px rgba(37, 99, 235, 0.24) !important;
}}
.pf-canvas-gallery .thumbnail-item img {{
    transition: transform 200ms cubic-bezier(0.2, 0.8, 0.2, 1) !important;
}}
.pf-canvas-gallery .thumbnail-item:hover img {{
    transform: scale(1.03) !important;
}}
.pf-canvas-gallery .caption-label {{
    background: rgba(15, 23, 42, 0.64) !important;
    backdrop-filter: blur(12px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(12px) saturate(160%) !important;
    color: #F8FAFC !important;
    border-top: 1px solid rgba(255, 255, 255, 0.14) !important;
    font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    padding: 4px 8px !important;
}}

.pf-status-bar {{
    padding: 9px 13px;
    border-radius: 11px;
    background: var(--pf-glass-subtle);
    border: 1px solid var(--pf-border);
    font-size: 0.80rem;
    color: var(--pf-text);
    font-variant-numeric: tabular-nums;
}}
.pf-meta-card {{
    background: var(--pf-glass-subtle);
    border: 1px solid var(--pf-border);
    border-radius: 12px;
    padding: 13px 15px;
    font-size: 0.81rem;
    line-height: 1.5;
    color: var(--pf-text);
}}
.pf-meta-card code {{
    background: var(--pf-code-bg);
    padding: 1px 5px;
    border-radius: 5px;
    font-size: 0.74rem;
    color: var(--pf-code-text);
}}

.progress-bar {{
    background: linear-gradient(90deg, #3B82F6 0%, #F97316 100%) !important;
}}
.accordion > .label-wrap {{
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    color: var(--pf-text) !important;
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }}
}}
"""
