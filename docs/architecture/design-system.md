# Design system — "Instrument Cluster"

> **Source of truth:** `src/styles/global.css` (tokens), `src/styles/primitives.css`
> (classes), `src/styles/typography.css` (prose and code), `public/toggle-theme.js`
> (theming).

Graphite ground, frosted panels used sparingly, hairline borders, tabular
numerals, small uppercase mono labels, one ice-blue accent. Dark by default.

**The standing rule:** a new visual idea should be a **token change in
`global.css`**, not a new class. Components use tokens, never literal palette
classes like `bg-slate-900` — that is what keeps both themes in step.

---

## How the layers stack

```mermaid
flowchart TB
  F["fonts.css<br/><i>generated — do not edit</i>"] --> TW["tailwindcss"]
  TW --> TY["typography.css<br/>prose, code blocks, KaTeX"]
  TY --> PR["primitives.css<br/>panel · label · readout · btn-primary · reveal · progress-bar"]
  G["global.css tokens<br/>:root = dark, html[data-theme=light] = override"]
  G -->|"@theme inline"| U["Tailwind utilities<br/>bg-background, text-accent, border-border …"]
  U --> PR
```

Import order is set at the top of `global.css` and matters — `typography.css`
and `primitives.css` both rely on Tailwind already being loaded.

---

## Tokens

Declared twice: on `:root, html[data-theme="dark"]` and again on
`html[data-theme="light"]`.

| Token | Role | Dark | Light |
|---|---|---|---|
| `--background` | page background | `#0b0e12` | `#f6f7f9` |
| `--element-background` | frosted panel surface | `rgba(20,25,32,.78)` | `rgba(255,255,255,.82)` |
| `--secondary-background` | faint fill (chips, inline code) | `rgba(230,237,243,.04)` | `rgba(15,23,42,.035)` |
| `--foreground` | body text | `#e6edf3` | `#12161c` |
| `--secondary-foreground` | muted and meta text | `#9aa7b4` | `#4a5563` |
| `--accent` | links, active state, diagram borders | `#5cc8ff` | `#0369a1` |
| `--accent-soft` | accent tint for hovers and pills | `rgba(92,200,255,.14)` | `rgba(3,105,161,.1)` |
| `--accent-foreground` | text on an accent fill | `#06121c` | `#ffffff` |
| `--muted` | neutral chip and button fill | `#1c232c` | `#e3e7ec` |
| `--border` | hairline borders | `rgba(230,237,243,.1)` | `rgba(15,23,42,.11)` |
| `--shadow` | elevated panel shadow | `0 24px 48px -24px rgba(0,0,0,.65)` | lighter |
| `--display-font` / `--heading-font` | body and headings | Inter stack | same |
| `--label-font` | `.label`, code language tags | JetBrains Mono → Fira Code | same |
| `--code-font` | code blocks | Fira Code → JetBrains Mono | same |
| `--code-bg` / `--code-border` / `--code-text` | code panel | `#0f1419` | `#ffffff` |
| `--code-line-highlight` | Shiki `[!code highlight]` row | accent @ 12% | accent @ 8% |

`@theme inline { … }` re-exports these as Tailwind v4 utilities: `bg-background`,
`bg-element`, `bg-secondary`, `text-foreground`, `text-secondary-foreground`,
`text-accent`, `bg-accent-soft`, `text-accent-foreground`, `bg-muted`,
`border-border`. Plus one utility, `max-w-app`.

Contrast for `--foreground`, `--secondary-foreground` and `--accent` against
`--background` is checked at WCAG AA (4.5:1) in both themes.

---

## Primitives

Six classes in `primitives.css`. Its header says it: *keep this list short.*

| Class | Use |
|---|---|
| `.panel` | `rounded-2xl border border-border bg-element backdrop-blur-md` — every card and tile |
| `.label` | mono, uppercase, `tracking-[0.2em]`, secondary colour — eyebrows like `PART 3 OF 10` |
| `.readout` | semibold + `font-variant-numeric: tabular-nums` — counts, stats, route-stop numerals |
| `.btn-primary` | the one filled button — accent background, `active:scale-[0.98]` |
| `.reveal` | scroll fade-in |
| `.progress-bar` | `fixed top-0 h-0.5 bg-accent` — the element itself is created at runtime by `src/scripts/post.ts` |

Two things that look like bugs and are not:

- **`.panel` hover lift applies to `a.panel` only.** A non-anchor interactive
  panel must also carry `.panel-interactive`, or it will not lift.
- **`.reveal`'s hiding rules are scoped under `.reveal-ready`**, which
  `src/scripts/reveal.ts` adds to `<html>` *after* it runs. The inversion is
  deliberate: writing `.reveal { opacity: 0 }` directly would hide content
  permanently whenever JS fails. This exact bug shipped once — post cards on
  `/posts` were invisible because the reveal script only ran on the homepage.

A `prefers-reduced-motion` block disables the fade and all panel translation.

---

## Theming

**Two themes: `dark` (default) and `light`.** `cyber` and `academic` were deleted
in P4; `public/toggle-theme.js` migrates stored values (`cyber` → dark,
`academic` → light) on read.

```mermaid
flowchart TB
  A["localStorage['theme']"] -->|set| B["Use it"]
  A -->|unset| C["Dark"]
  OS["OS prefers-color-scheme"] -.->|"deliberately ignored"| C
  B --> D["html[data-theme]"]
  C --> D
  D --> E["CSS tokens resolve"]
  D --> F["MutationObserver in Mermaid.astro<br/>re-renders every diagram"]
```

The contract, from the script's own comment: **the reader's stored choice always
wins, and with no stored value the site is dark.** The OS preference is never
consulted. Adding a `prefers-color-scheme` block would contradict this — an
earlier version did, and it overrode the reader's explicit choice.

`Layout.astro` hard-codes `data-theme="dark"` on `<html>` and `:root` carries the
dark tokens, so an un-scripted first paint is already dark — no flash. The
toggle is `#theme-btn` in `Header.astro`, wired on load and re-wired on
`astro:after-swap`; an `astro:before-swap` handler copies `<meta name="theme-color">`
into the incoming document so the Android address bar does not flicker across
view transitions.

The `dark:` variant is **hand-rolled**, not Tailwind's media-query default:

```css
@custom-variant dark (&:where([data-theme=dark], [data-theme=dark] *));
```

---

## Gotchas

1. **`src/styles/fonts.css` is generated.** Its header says "do not edit by
   hand". Regenerate with `node scripts/vendor-fonts.mjs`.
2. **Some `typography.css` rules sit outside `@layer base` on purpose** —
   commented "unlayered so it beats the typography plugin". Inline code is the
   main case: the plugin injects literal backticks via `::before`/`::after`, and
   these rules reset them to `content: none`. Moving them into the layer silently
   restores the backticks.
3. **Shiki emits no colours.** `defaultColor: false` in `astro.config.ts` means
   code is coloured entirely by `--shiki-light` / `--shiki-dark` variables and the
   paired rules in `typography.css`. Change one without the other and every code
   block goes monochrome — which is exactly what was wrong before P4.
4. **`pre.astro-code` has `padding-top: 2.25rem`** only for real languages, to
   clear the language label (top-left) from the copy button (top-right).
   Shrinking it collides them.
5. **Mermaid colours come from these tokens at runtime**, resolved through a
   hidden probe element. Mermaid's own parser accepts only hex and `rgb()`/`rgba()`
   — not `color-mix()`, not `color(srgb …)` — so a token with alpha must be
   flattened before it is handed over. Never hardcode hex in a diagram.
   See [post-page.md](post-page.md).
