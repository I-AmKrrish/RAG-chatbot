# Design System: DocMind Research Workspace
**Project ID:** 9153198865946785402

## 1. Visual Theme & Atmosphere
DocMind is an **Editorial Research Workspace** crafted for researchers, engineers, and analysts verifying claims against indexed technical PDFs. The atmosphere is calm, high-contrast, and utilitarian—pairing the focused clarity of a modern AI notebook with the rigor of a document-verification instrument. Rather than decorative gradients or heavy drop shadows, the interface relies on **tonal obsidian-slate layering**, **crisp 1px hairline borders**, **generous editorial reading widths**, and **purposeful semantic accents** so long technical responses and verbatim source excerpts remain effortless to scan.

---

## 2. Color Palette & Roles

### Surfaces & Neutrals
- **Deep Obsidian Slate (`#0B1120`)** — Primary workspace canvas; prevents eye strain and halation during extended technical reading.
- **Midnight Rail Slate (`#111827`)** — Left workspace sidebar, sticky top context bar, and frosted floating composer backdrop.
- **Editorial Tint Navy (`#131C2E`)** — Assistant editorial response blocks, subtly lifting generated answers off the primary canvas.
- **Elevated Slate (`#1E293B`)** — Knowledge Library panel, evidence cards, status pills, and form inputs.
- **Interactive Slate Hover (`#263349`)** — Hover and active-thread highlight states for sidebar thread items, source chips, and starter prompt cards.
- **Crisp Frost White (`#F1F5F9`)** — Primary body prose, headings, and high-emphasis UI labels.
- **Muted Cool Slate (`#94A3B8`)** — Secondary labels, metadata timestamps, and verbatim chunk excerpt text.
- **Subtle Hairline Slate (`#293548`)** — 1px structural dividers, card borders, and table rules; **Steel Outline (`#64748B`)** is used for higher-emphasis input outlines.

### Semantic & Interactive Accents
- **Electric Cobalt (`#3B82F6`)** — Active focus rings, assistant response `3px` left accent bar, inline citation tags, and upload/retrieval icons.
- **Primary Action Cobalt (`#2563EB`)** — Primary pill buttons (`+ New Chat`, Send query) and active `"Append to library"` toggle fills with pure white (`#FFFFFF`) text.
- **Deep Cobalt Bubble (`#1D4ED8`)** — Right-aligned user prompt bubbles and primary button hover states with pure white (`#FFFFFF`) text.
- **Verified Emerald (`#10B981`)** — Database readiness indicator (`READY · 3 docs indexed`), FlashRank relevance scores, and grounded verification icons, paired with **Deep Emerald Container (`#003824`)** and **Mint Text (`#6FFBBE`)** for success banners.
- **Boundary Amber (`#F59E0B`)** — Intentional out-of-domain strict refusal accent (`3px` left border on refusal cards), paired with **Warm Amber Container (`#472A00`)** and **Soft Amber Text (`#FFDDB8`)** to clearly distinguish corpus boundaries from system errors.
- **Alert Coral Red (`#EF4444`)** — Reserved strictly for missing index (`No Index Loaded`) or indexing failure states, paired with **Deep Crimson Container (`#68000A`)** and **Soft Rose Text (`#FFDAD7`)**.

---

## 3. Typography Rules
DocMind pairs **Inter** for readable editorial prose and UI chrome with **JetBrains Mono** for machine-verified citations, page badges, and verbatim document chunks:

- **Display & Headings (`Inter`, Semi-Bold `600`)**:
  - Large Headline (`24px`, `32px` line-height, `-0.4px` tight tracking) for major workspace headers.
  - Section Headline (`18px`, `26px` line-height, `-0.2px` tracking) for onboarding/empty-state hero titles.
  - Card & Thread Title (`15px`, `22px` line-height, `-0.1px` tracking) for brand wordmark, active thread header, and starter cards.
- **Editorial Body (`Inter`, Regular `400`)**:
  - Primary Reading Body (`15px`, `24px` line-height / `1.6` ratio) for user prompts and assistant answers.
  - Secondary Body (`13px`, `20px` line-height) for helper hints, table cells, and starter card descriptions.
- **UI Labels (`Inter`, Medium `500`)**:
  - Standard Label (`13px`, `18px` line-height) for buttons, accordion headers, and thread titles.
  - Compact Label (`12px`, `16px` line-height, `+0.2px` tracking) for section headers (`THREAD HISTORY`) and status badges.
- **Technical & Citation Monospace (`JetBrains Mono`)**:
  - Evidence Excerpt (`13px` Regular `400`, `20px` line-height) for verbatim retrieved chunks, equations, and code blocks.
  - Micro-Citation & Telemetry (`12px` Medium `500`, `16px` line-height, tabular numerals) for source chips (`deeplearning.pdf · p. 16`), FlashRank scores (`0.96`), and engine/scope pills.

---

## 4. Component Stylings
- **Buttons**:
  - *Primary Pill*: Full pill-shaped (`9999px`) buttons in Primary Action Cobalt (`#2563EB`) with white text (`#FFFFFF`), transitioning to `#1D4ED8` on hover (`120ms ease-out`).
  - *Secondary & Ghost*: Subtly rounded (`8px`) Elevated Slate (`#1E293B`) buttons with `1px` `#293548` borders for secondary actions, and compact `6px`-rounded ghost icon buttons (`32px × 32px`) for thread deletion.
- **Cards & Containers**:
  - *Assistant Editorial Block*: Subtly rounded (`8px`) on Editorial Tint Navy (`#131C2E`) with a `1px` `#293548` border and a `3px` solid Electric Cobalt (`#3B82F6`) left accent bar (switching to Boundary Amber `#F59E0B` for strict refusals).
  - *Evidence Card*: Subtly rounded (`8px`) Elevated Slate (`#1E293B`) card with a `#111827` header bar displaying `Chunk N · filename · Page P` and FlashRank score, above a monospace excerpt body.
  - *User Prompt Bubble*: Generously rounded (`16px`) Deep Cobalt (`#1D4ED8`) bubble, right-aligned up to `72%` of the reading column.
  - *Source Evidence Accordion*: Collapsible `8px`-rounded `#111827` drawer directly beneath each assistant answer, displaying `6px`-rounded clickable source chips and stacked Evidence Cards (`200ms` decelerating expand curve).
- **Inputs & Forms**:
  - *Floating Sticky Composer*: Moderately rounded (`12px`) frosted container (`#111827/90` with backdrop blur) and `1px` `#293548` border, housing a borderless `15px` input and a `36px` circular cobalt send button.
  - *Dropzone & Selectors*: `6px`-rounded `#111827` inputs with dashed (`#293548` → `#3B82F6` on hover) dropzone borders and `1px` Electric Cobalt focus rings.
- **Badges & Status Pills**:
  - Pill-shaped (`9999px`) scope/engine pills in the sticky header (`Scope: All Documents`, `Engine: Hybrid + Re-rank`), emerald-dot readiness footers, and `6px`-rounded semantic warning/error tags.

---

## 5. Layout Principles
- **Two-Zone + Evidence Drawer Structure**: On desktop (`≥ 1024px`), a fixed `300px` **Left Workspace Rail** (`#111827`) anchors the Brand Header, Knowledge Library panel, Persistent SQLite Thread History, and System Footer, separated by a `1px` `#293548` vertical rule from the main workspace (`#0B1120`). On narrower viewports, the rail collapses behind a mobile menu toggle.
- **Sticky Context & Centered Reading Column**: A sticky **Top Context Bar** displays the active thread title alongside live Scope and Engine pills. Beneath it, the **Conversational Canvas** is centered at a `820px` max-width with `24px` page margins so prose lines stay within optimal reading measure.
- **Grid & Elevation Discipline**: All padding, gaps, and margins snap to a strict `4px` / `8px` spacing scale (`4px`, `8px`, `12px`, `16px`, `24px`, `32px`). Depth is communicated through **tonal surface stepping and `1px` hairline borders** rather than drop shadows, keeping the workspace crisp and distraction-free.
