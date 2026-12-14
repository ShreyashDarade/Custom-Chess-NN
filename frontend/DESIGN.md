# Design system

Calm, information-dense "pro tool" UI. Every value lives in `src/styles/tokens.css`; components use token names, never raw values.

## Color
- **Neutrals** (`--bg`, `--surface-1..3`, `--border`, `--text-1..3`): page, panels, hairlines, text. Dark is the default; light is a separately chosen set, not an inversion. `system` follows the OS.
- **Ink** (`--ink`, `--ink-text`): the primary button, inverted against the theme (white on dark, near-black on light).
- **Accent / signal blue** (`--accent`): focus rings, selection, links, the active nav marker. It is not used for decoration.
- **Brass** (`--brass`): champions, crowns and highlighted ratings only.
- **Status** (`--success`, `--warning`, `--danger`, plus the fixed `--status-*`): always shown with an icon and a label.
- **Data viz**: `--series-1..8` is the validated categorical order, with separate light and dark steps. `--seq-*` is a sequential ramp and `--div-*` a diverging blue↔red ramp with a grey midpoint.
- **Move classes**: `--cls-*`.
- **Board themes**: `data-board="slate | walnut | tournament | mono"` sets `--sq-*`.
- **No violet**: violet is never used as an accent.

## Type
- **Families**: Geist Variable for UI and Geist Mono for SAN, FEN, ids and clocks.
- **Scale**: 11 / 12 / 13 / 14 (body) / 16 / 20 / 24 / 32 / 48.
- **Weights**: 400, 500 and 600.
- **Figures**: tabular figures in tables and on axes only.

## Spacing and shape
- **Spacing**: 4px base (`--space-1..16`).
- **Radius**: 3 / 5 / 8 / 12px and full.
- **Shadows**: two (`--shadow-1`, `--shadow-2` for overlays).
- **Controls**: 34px tall; 28px for the small size.

## Components
- **Panel**: the only card, with a hairline border, `surface-1` and an optional header row.
- **Buttons**: primary (ink), secondary, ghost, danger and accent.
- **Other primitives**: Segmented, Tabs (roving focus), Dialog (native `<dialog>`), Popover, Field / Input / Select / Switch / NumberField, Badge, KpiTile, ProgressBar, WdlBar and toasts.
- **Charts**: ChartPanel provides the legend plus a chart/table toggle.
  - Lines are 2px and gridlines are 1px.
  - Tooltips follow a crosshair.
  - There is never a second y-axis.

## Motion
- **Durations**: 120 / 200 / 320ms with ease-out curves.
- **Pieces**: slide with a transform transition, 180ms.
- **Reduced motion**: when the user asks for reduced motion, every duration drops to 0.

## Icons and art
- **Icons**: Lucide at 1.8 stroke.
- **Pieces**: the original "Facet" set (`src/components/board/pieces.tsx`). Credits are on `/about`.
