# Design System Master File — PixelForge AI (UI UX Pro Max × macOS Glassmorphism)

**Project:** PixelForge AI (`v0.1.0`)
**Style:** UI UX Pro Max Signature Dual-Aurora Glassmorphism + macOS Translucent Studio (Dark & Light)
**Design Dials:** Variance `7/10` (Editorial Glass Bento) | Motion `4/10` (160–200ms Crisp) | Density `7/10` (Calm & Scannable)

---

## Signature Visual DNA

| Element | Dark Mode (`.dark`) | Light Mode (`.pf-light`) |
|---------|---------------------|--------------------------|
| Canvas Base | `#060913` (Deep Midnight) | `#F6F8FC` (Frosted Apple Mist) |
| Dual Aurora Orbs | Royal Blue `rgba(37, 99, 235, 0.36)` (left) + Warm Sunset Orange `rgba(234, 88, 12, 0.24)` (right) | Soft Blue `rgba(59, 130, 246, 0.24)` (left) + Soft Peach `rgba(251, 146, 60, 0.22)` (right) |
| Brand Wordmark Gradient | `#3B82F6` → `#60A5FA` → `#F97316` | `#2563EB` → `#6366F1` → `#EA580C` |
| Frosted Glass Card | `rgba(17, 24, 39, 0.56)` + `blur(24px) saturate(170%)` | `rgba(255, 255, 255, 0.76)` + `blur(24px) saturate(180%)` |
| Hairline Border & Highlight | `1px solid rgba(255,255,255,0.11)` + `inset 0 1px 0 rgba(255,255,255,0.14)` | `1px solid rgba(15,23,42,0.08)` + `inset 0 1px 0 rgba(255,255,255,0.95)` |
| Primary CTA Button | Royal Blue `#2563EB` → `#3B82F6` | Royal Blue `#2563EB` → `#3B82F6` |
| Tag Pills (Card Footer) | `rgba(59, 130, 246, 0.16)` fill · `#60A5FA` text | `rgba(37, 99, 235, 0.10)` fill · `#1D4ED8` text |
| Text Hierarchy | `#F8FAFC` primary · `#94A3B8` secondary | `#0F172A` primary · `#475569` secondary |

## Typography, Icons & Interaction Rules

- **Display / UI Sans:** Plus Jakarta Sans, Inter, SF Pro Display, Segoe UI Variable, system-ui
- **Monospace:** JetBrains Mono, Cascadia Code, Consolas (`tabular-nums`)
- **Icons:** Crisp `1.5px` stroke inline vector SVGs with `aria-hidden="true"` (zero emojis)
- **Theme Toggle:** Live Sun/Moon button in floating macOS pill navbar, persisted in `localStorage`
- **Accessibility:** WCAG `>= 4.5:1` contrast in both Dark & Light modes, `2px` focus rings, `prefers-reduced-motion`
