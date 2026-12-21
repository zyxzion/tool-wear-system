# Design System — ToolWear

> Matte-Black Precision Laboratory (`brand-identity-canon-saville-catalog-sleeve` · `seed:4930679e6f785dff`)
> Applies identically to `frontend/static/index.html` (FastAPI live app) and `docs/index.html` (GitHub Pages interactive demo).

## 1. Visual Philosophy

- **Surface Model:** Matte obsidian optical laboratory ground (`#0B0D10`) with flat hairline-ruled planes (`#11141A` / `#171B23`). Zero drop shadows, zero colored glow halos, zero thick one-sided accent borders, and zero decorative CSS grid backgrounds.
- **Elevation:** Declared once via `1px solid` hairline borders (`#222834` default, `#323B4C` strong/interactive).
- **Motion:** Fast, functional state transitions only (`140ms ease-out` on controls/borders, `220ms ease-out` on progress/confidence bars). No decorative page-load animations.

## 2. Color Tokens (`:root`, `color-scheme: dark`)

| Role | Token | Value | Purpose |
| :--- | :--- | :--- | :--- |
| Ground | `--bg` | `#0B0D10` | Main viewport ground |
| Surface | `--surface` | `#11141A` | Primary panels, KPI ledger, chart cards |
| Surface 2 | `--surface-2` | `#171B23` | Interactive controls, inputs, ghost buttons, tier rail |
| Surface 3 | `--surface-3` | `#1E242E` | Hover fill, meter tracks |
| Optical Stage | `--stage` | `#080A0D` | Recessed specimen dropzone & diagnostic report container |
| Border | `--border` | `#222834` | Structural 1px hairline dividers |
| Border Strong | `--border-strong` | `#323B4C` | Input, pill, ghost button, and secondary borders |
| Text | `--text` | `#F1F5F9` | Primary headings & body (>15:1 on `#0B0D10`) |
| Text Secondary | `--text-sec` | `#A8B1C2` | Subtitles, labels, nav tabs (>7.5:1) |
| Muted | `--muted` | `#8E97A8` | Hints, timestamps, empty states (>5.5:1) |
| Accent | `--accent` | `#38BDF8` | Active nav underline, focus outline, L1/L2 highlights, chart series |
| Primary Button | `--btn-bg` / `--btn-fg` | `#F1F5F9` / `#0B0D10` | Crisp monochrome high-contrast primary actions (>17:1) |

### Semantic Status Pairs (All WCAG AA ≥ 4.5:1)

- **OK / Mild Wear / Active Tool:** `#4ADE80` text on `#0E2419` (`#1C4A32` border)
- **Warn / Moderate Wear / Degraded:** `#FBBF24` text on `#271C0B` (`#543B14` border)
- **Critical / Severe Wear / Unresolved Alert:** `#FCA5A5` text on `#2B1215` (`#5E2329` border; hover `#3D171C` / `#FECACA`)
- **VLM Layer 3 Review:** `#C4B5FD` text on `#1D1733` (`#3D2F6E` border)
- **Neutral / Rejected Non-Tool / Retired:** `#CBD5E1` text on `#1C212B` (`#313A4B` border)

## 3. Typography

- **UI Sans:** `Manrope` with `-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif` fallback.
- **Data Mono:** `JetBrains Mono` strictly for tool IDs, KPI numerals, wear measurements (`VB mm`), confidence percentages, latencies, and timestamps (`font-variant-numeric: tabular-nums`).
- **Scale & Floors:**
  - Functional text floor: `12px` minimum everywhere (never `< 12px`)
  - Body: `14px` / `1.55`
  - Panel title (`h2`): `16px` / weight `600`
  - Page title (`h1`): `24px` / `1.32` / weight `600` / tracking `-0.025em`
  - Verdict level: `26px` / weight `700`
  - KPI numerals: `30px` / `1.1` / weight `600` / tracking `-0.03em`
- **Heading outline:** Strict `h1 → h2 → h3` order with zero skipped levels.

## 4. Layout Shell & Signature Components

1. **Sticky Top Command Shell (`56px`):** Brand mark (`ToolWear`), 6 horizontal tabs with `2px` `#38BDF8` active indicator, unresolved alert shortcut, refresh button, user/role chip, and logout. Wraps cleanly to a horizontally scrollable tab strip at `<= 960px`. No demo badge or repo link in `docs/index.html`.
2. **Unboxed 4-Column KPI Ledger:** Single `1px`-bordered container split into 4 equal cells by hairline dividers.
3. **Saville Tool Fleet Spectrum Strip:** Coded horizontal catalog strip of all tools in service; color communicates health (`ok` / `warn` / `crit` / `retired`). Hover/focus decodes exact live metrics in monospace; clicking selects the tool and updates the VB wear trend chart below.
4. **3-Tier Optical Inspection Stage (`图像识别`):** Flush 3-column cascade rail (`L1 CLIP` → `L2 ResNet18 E3 τ=95%` → `L3 VLM / Safe Fallback`) paired with a recessed `#080A0D` dropzone and hairline-divided diagnostic report (verdict row, calibrated `τ=95%` confidence vernier bar, L1 CLIP 3-domain scores, L2 3-class probabilities + `local_prediction` comparison, full-bordered semantic callouts).
5. **Dark-Calibrated ECharts:** Transparent canvas background, tooltip `#171B23` / border `#323B4C`, split lines `rgba(255,255,255,0.06)`, donut border `#11141A`, ISO 3685 `0.30 mm` markLine in `#FCA5A5`.
6. **Toasts:** Fixed bottom-right (`bottom: 20px; right: 20px`), full-width bottom on mobile (`<= 640px`), never obstructing the header.

## 5. Verification Bar

- `impeccable detect --json frontend/static/index.html docs/index.html` → exit `0`, `[]` (0 findings).
- Zero inline JS syntax errors (`node vm.Script`).
- `pytest tests/test_optimizations.py tests/test_phase2_pipeline.py` → `11/11` pass.
- FastAPI `TestClient` `GET /` → `200`, byte-identical to `frontend/static/index.html`.
