# The post page

> **Source of truth:** `src/layouts/PostDetails.astro` (140 lines) and the
> components it composes: `PostHeader`, `SeriesRoute`, `ArticleToc`, `PostEnd`,
> `SeriesNav`, `Mermaid`, plus `src/scripts/post.ts`.

Before P6 this was one 1,487-line file with an inline Mermaid CDN loader, four
hardcoded colour palettes and a DOM-cloning table of contents. It is now a thin
layout over small components. **The most important thing to understand is which
parts you write and which parts are generated** — getting that wrong produces
duplicate navigation, which is the single most common content bug here.

---

## Composition

```mermaid
flowchart TB
  L["PostDetails.astro"] --> H["Header · BackButton"]
  L --> M["main[data-pagefind-body]"]
  M --> PH["<b>PostHeader</b><br/>chips · h1 · date"]
  PH --> SR["<b>SeriesRoute</b><br/>numbered route stops"]
  M --> W[".article-wrapper — CSS grid"]
  W --> A["article#article.app-prose<br/><b>&lt;Content /&gt;</b> ← your markdown"]
  W --> TOC["<b>ArticleToc</b><br/>sticky, ≥1024px"]
  M --> TG["Tags · ShareLinks"]
  M --> PE["<b>PostEnd</b><br/>prev/next · related · cheatsheets"]
  L --> ME{{"hasMermaid?"}}
  ME -->|yes| MM["<b>Mermaid</b> — script only"]
  L --> F["BackToTopButton · Footer"]
```

`.article-wrapper` is `minmax(0, 1fr)` on mobile and `minmax(0, 1fr) 240px` at
≥1024px. The `minmax(0, …)` matters: without it a wide equation overflows the
column at 375px.

---

## Generated versus authored

| Rendered on the page | Where it comes from |
|---|---|
| Difficulty / track / read-time chips | `difficulty`, `track`, `estimated_read_time` frontmatter |
| `<h1>` and date | `title`, `pubDatetime` |
| **"Part 3 of 10" route strip** | `SeriesRoute`, from `series_id` + `series_order` |
| Table of contents | `ArticleToc`, from `render().headings` (depth 2–3) |
| Heading `#` anchors | `src/scripts/post.ts` |
| Code-block copy buttons | `src/scripts/post.ts` |
| Reading-progress bar | `src/scripts/post.ts` |
| Diagrams | `Mermaid.astro`, from ` ```mermaid ` fences |
| **Previous / Next** | `SeriesNav` inside `PostEnd` |
| Related posts | `PostEnd`, scored from shared tags |
| Related cheatsheets | `PostEnd`, from `src/data/cheatsheets.ts` |
| Tags, share links | `tags` frontmatter, `SHARE_LINKS` |
| **The body** | **your markdown** |
| "What I'd remember" / "Where to go next" sections | **your markdown** |

**So: never hand-write a "Part N of M" line, a Previous/Next line, a table of
contents, or a series banner.** `SeriesRoute` renders at the top and `PostEnd`
at the bottom, so a hand-written line appears twice. P6 deleted 41 of them.

---

## The components

**`PostHeader.astro`** — chips (rendered only if track, difficulty or read time
exist), `<h1>` with a view-transition name, `Datetime`, `EditPost`, then
`SeriesRoute`.

**`SeriesRoute.astro`** — renders **nothing** for a standalone post. For a series
member it shows `Part N of M` (or `Overview` for the hub at `series_order: 0`)
linking to `/learn/<track>#series-<id>`, then a row of circular stops — the hub
as `◎`, parts as their number. The current stop is filled and carries
`aria-current="page"`; a client script rings the stops the reader has already
read, from `getRead()` in `src/scripts/progress.ts`.

**`ArticleToc.astro`** — built at build time from `render().headings`, filtered
to depth 2–3. Hides itself below 3 headings and below 1024px. Sticky at
`top: 5.5rem`, with an IntersectionObserver scrollspy
(`rootMargin: "-80px 0px -66% 0px"`) setting `aria-current="true"`.

**`PostEnd.astro`** — three blocks, after your own closing sections:

1. `SeriesNav` — series prev/next, or newest-first among the track's standalone
   posts.
2. **Related posts**, rarity-weighted: `weight(tag) = 1 / log2(1 + count(tag))`,
   so a rare shared tag counts far more than a broad one. Score is
   `shared*2 + sameTrack − 0.5*sameSeries` — same-series posts are *penalised*
   because `SeriesRoute` already lists them. Threshold 1.5, top 3,
   `type: personal` excluded. A post tagged only with broad tags may legitimately
   show none.
3. **Related cheatsheets** for the post's track, max 3, plus an "all of \<track\>"
   link.

**`Mermaid.astro`** — a component with no markup, only a script. Gated in
`PostDetails.astro` by `hasMermaid = /```\s*mermaid/.test(post.body)`, so the
Mermaid chunk only ships to pages that have a diagram.

```mermaid
flowchart TB
  S["pre[data-language='mermaid']<br/><i>Shiki tags the pre, not the code</i>"]
  S --> R["Read &lt;code&gt; text only"]
  R --> D["Replace pre with div.mermaid<br/>stash source in data-src"]
  D --> I["await import('mermaid')<br/><i>code-split, no CDN</i>"]
  T["CSS custom properties"] --> P["Hidden probe span<br/>→ channels → flatten alpha"]
  P --> I
  I --> SVG["SVG, overflow: visible"]
  SVG --> HS["Re-scroll to location.hash"]
  TH{{"data-theme changes"}} -->|MutationObserver| D
```

Four non-obvious details, each of which was a bug once:

- **Reads `<code>` text only.** The `<pre>` wrapper may also hold the copy
  button, whose "Copy" label would otherwise land inside the diagram source.
- **Colours resolve through a probe element.** Mermaid's parser accepts only hex
  and `rgb()`/`rgba()`, not `color-mix()` and not WebKit's `color(srgb …)`, so
  every token is parsed into channels and alpha-flattened before being handed
  over. Node fills are a 14% accent tint over `--element-background`.
- **Re-scrolls to `location.hash` after first render**, because diagrams are
  taller than their source blocks and push the target heading out of view.
- **Sets `svg.style.overflow = "visible"`**, or Mermaid clips long labels.

**`src/scripts/post.ts`** — on every `astro:page-load`: creates or reuses
`#reading-progress`, adds `#` anchors to `h2/h3/h4[id]`, and wraps each
`pre:not([data-language='mermaid'])` in a relative div with a **Copy** button
appended to *the wrapper, not the `<pre>`* — so the button text is never copied.
Every step is guarded by a marker, so double-running is harmless.

> `post.ts` skipping Mermaid `<pre>`s and `Mermaid.astro` reading only `<code>`
> are two halves of one interlock. Change either and diagram source picks up a
> stray "Copy".

---

## Search indexing

`<main data-pagefind-body>` is what makes a post indexable. `SeriesRoute`,
`ArticleToc`, `PostEnd` and the back links carry `data-pagefind-ignore` so
navigation chrome does not pollute results. Dropping the first removes a page
from search; dropping the second fills results with boilerplate.

---

## View transitions

`<ClientRouter />` is enabled site-wide, so the document survives navigation.
Everything client-side hangs off **`astro:page-load`**, and anything registered
at document level is registered **once, outside** the per-load init — otherwise
handlers stack on every navigation. `PostDetails.astro` keeps the previous
teardown in a `stop` variable and calls it before re-arming `watchArticle`.

## MDX

One post uses `.mdx` (`interview-prep/interview-problem-solving-flow.mdx`).
Prefer `.md`; reach for `.mdx` only when a post genuinely needs a component.
