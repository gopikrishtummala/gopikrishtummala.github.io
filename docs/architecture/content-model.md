# Content model

> **Source of truth:** `src/content.config.ts` (schema), `src/data/tracks.ts`,
> `src/data/series.ts`, `src/data/cheatsheets.ts` (vocabulary),
> `scripts/check-content.mjs` (the rules). If this file and those disagree,
> they are right.

One content collection, `blog`, loaded from `src/data/blog/**` by a glob that
skips anything starting with `_`:

```ts
loader: glob({ pattern: "**/[^_]*.{md,mdx}", base: "./src/data/blog" })
```

99 posts today (98 `.md`, one `.mdx`), across 7 tracks and 8 series, plus 22
cheatsheets that live outside the collection.

---

## The three layers

```mermaid
flowchart TB
  subgraph V["Vocabulary — src/data/*.ts"]
    T["tracks.ts<br/>TRACK_NAMES"]
    S["series.ts<br/>SERIES_IDS"]
  end
  subgraph Sch["Schema — src/content.config.ts"]
    Z["z.enum(TRACK_NAMES)<br/>z.enum(SERIES_IDS)"]
  end
  subgraph C["Content — src/data/blog/**"]
    P["post frontmatter<br/>track / series_id / series_order"]
  end
  T --> Z
  S --> Z
  Z -->|validates| P
  P --> Pg["Track pages, homepage tiles,<br/>series navigation, /posts filters"]
  T --> Pg
  S --> Pg
```

The enums are **not** hardcoded strings. `content.config.ts` imports
`TRACK_NAMES` and `SERIES_IDS`, so the two data files *are* the schema's
vocabulary. **Adding a track or series is a data-file edit first** — until the
value exists there, no post can declare it and the build fails.

---

## Frontmatter

Every field accepted by the schema. Only three are required.

| Field | Type | Required | Default |
|---|---|---|---|
| `title` | string | **yes** | — |
| `description` | string | **yes** | — |
| `pubDatetime` | date | **yes** | — |
| `modDatetime` | date, nullable | no | — |
| `author` | string | no | `SITE.author` |
| `tags` | string[] | no | `["others"]` |
| `draft` | boolean | no | — |
| `featured` | boolean | no | — |
| `ogImage` | image or string | no | generated `/…/index.png` |
| `canonicalURL` | string | no | — |
| `hideEditPost` | boolean | no | — |
| `timezone` | string (IANA) | no | `SITE.timezone` |
| `track` | enum of track **names** | no | — |
| `series_id` | enum of series **ids** | no | — |
| `series_order` | integer ≥ 0 | no | — |
| `type` | `deep-dive` \| `engineering-note` \| `interview` \| `personal` | no | `deep-dive` |
| `difficulty` | `Beginner` \| `Intermediate` \| `Advanced` | no | — |
| `interview_relevance` | array of `Theory` \| `System Design` \| `Coding` \| `Behavioral` \| `ML-Infra` | no | — |
| `related_paper` | string | no | — |
| `estimated_read_time` | number (minutes) | no | — |

**There is no `slug` field.** It was removed in P1; adding one fails the build.
The URL comes from the file's location — see [overview.md](overview.md).

### The name-versus-id trap

This is the single most common mistake:

```yaml
track: Computer Vision        # the track NAME
series_id: computer-vision    # the series ID
```

`track` takes `TRACKS[].name` (`"MLOps & Production"`, ampersand and all).
`series_id` takes `SERIES[].id`. Writing `track: computer-vision` fails the Zod
enum. They happen to look similar for some tracks, which is exactly why it
catches people out.

---

## Track versus series

A **track** is a subject area and a URL namespace (`/learn/<id>`). A **series**
is one ordered journey inside a track. A track holds zero or more series plus
standalone posts; a series belongs to exactly one track.

```mermaid
flowchart TB
  TR["Track: Agentic AI<br/><i>/learn/agentic-ai</i>"]
  S1["Series: agentic-ai<br/>Agentic AI Design Patterns"]
  S2["Series: agent-harnesses<br/>Agent Harnesses"]
  SA["Standalone posts<br/><i>no series_id</i>"]
  TR --> S1
  TR --> S2
  TR --> SA
  S1 --> H["series_order: 0<br/>hub / overview"]
  S1 --> P1["series_order: 1"]
  S1 --> P2["series_order: 2"]
  S1 --> P3["series_order: 3"]
```

The seven tracks and eight series:

| Track id | Track name (use this in `track:`) |
|---|---|
| `fundamentals` | Fundamentals |
| `gen-ai` | GenAI Systems |
| `mlops` | MLOps & Production |
| `robotics` | Robotics |
| `agentic-ai` | Agentic AI |
| `computer-vision` | Computer Vision |
| `ml-system-design` | ML System Design |

| Series id | Title | Track |
|---|---|---|
| `computer-vision` | Computer Vision: How Machines See | Computer Vision |
| `autonomous-stack` | The Autonomous Stack | Robotics |
| `diffusion` | Diffusion Models | GenAI Systems |
| `mlops-map` | Infrastructure-First MLOps | MLOps & Production |
| `agentic-ai` | Agentic AI Design Patterns | Agentic AI |
| `agent-harnesses` | Agent Harnesses | Agentic AI |
| `mlsd-formula` | The ML System Design Formula | ML System Design |
| `mlsd-case-studies` | ML System Design Case Studies | ML System Design |

Note `agentic-ai` is both a track id and a series id. They are different
namespaces; this is legal and currently true.

### `series_order: 0` is the hub, not "first"

Parts run `1..N`. `0` is reserved for one optional hub post — a map or overview
the numbered parts hang off. A 10-part series with a hub renders 11 route stops
but still reads "Part 3 of 10", because the total counts parts only.

### Standalone posts

Omit `series_id` and `series_order`. The post still belongs to its track and
still gets prev/next — `SeriesNav` steps through the track's standalone posts
newest-first instead of by series order.

### Posts with no track

`type: personal` exempts a post from needing a track. Three posts use it today:
the two under `personality-development/` and the one under `research/`. Anything
else without a track fails the build.

---

## The registry layer: `src/data/*.ts`

Five files, none of which import anything from the site, so they are safe to
import from `content.config.ts`.

| File | What it drives |
|---|---|
| `tracks.ts` | `TRACKS` + `TRACK_NAMES`, `getTrackById`, `getTrackByName`, `renderPathStep`. The schema enum, `/learn/<id>` pages, homepage tiles, the Learn menu, track chips. |
| `series.ts` | `SERIES` + `SERIES_IDS`, `getSeriesById`. The schema enum, series navigation, the prerequisites and outcomes shown above each module list. |
| `cheatsheets.ts` | `CHEATSHEET_GROUPS` → `CHEATSHEETS`, `getCheatsheetsForTrack`. The `/cheatsheets` index and the related-cheatsheet block in `PostEnd`. |
| `nav.ts` | `NAV_LINKS` — the header's static links. Learn is generated from tracks × series; Tags and Archives are deliberately absent and reachable from `/posts`. |
| `career.ts` | `CAREER` timeline on the homepage, keyed to logos in `public/icons/organizations` via `OrgName`. |

**Cheatsheets are not in the collection.** They are static markdown pages under
`src/pages/cheatsheets/` using `CheatsheetLayout.astro`. `cheatsheets.ts` is a
parallel registry that gives each one a `track` (or `null`) so track pages and
`PostEnd` can cross-link them. Adding a sheet means both a file and an entry —
see [../writing/cheatsheets.md](../writing/cheatsheets.md) §12.

---

## What the build enforces

`scripts/check-content.mjs` runs **before** Astro, so these fail fast. It catches
the relational rules a per-file Zod schema structurally cannot see:

| Rule | Why it exists |
|---|---|
| Every non-draft post has a `track`, unless `type: personal` | An untracked post is unreachable from `/learn` |
| `series_id` and `series_order` are set together | One without the other is always a mistake |
| `series_order` is unique and contiguous `1..N` | A gap breaks "Part 3 of 10" |
| At most one hub (`series_order: 0`) per series | Two hubs make the route strip ambiguous |
| A post's `track` matches its series' `track` | Otherwise the post appears under a track its series does not belong to |
| Every track and every series has at least one post | An empty `/learn` page is a dead end |
| No two posts resolve to the same URL | Silent overwrite at build time |
| Cheatsheet files and `cheatsheets.ts` correspond 1:1, with valid tracks | A sheet missing from the list is invisible; a list entry with no file is a dead link |

It imports the `.ts` data files directly using Node's type stripping, so it needs
Node ≥ 22.18.

`scripts/check-links.mjs` runs **after** the build and resolves every internal
link in `dist/`, including `#fragment` targets.

---

## Adding content

**A post in an existing series**

1. Create `src/data/blog/<folder>/<file>.md`. The folder decides the URL.
2. Frontmatter: `title`, `description`, `pubDatetime`, `track` (the name),
   `series_id` (the id), `series_order` (next free integer).
3. Write the body. **Do not** write "Part 3 of 10" or a Previous/Next line —
   `SeriesRoute` and `PostEnd` generate both. See [post-page.md](post-page.md).
4. `pnpm build`.

**A standalone post** — the same, minus `series_id` and `series_order`.

**A new series**

1. Add an entry to `src/data/series.ts` with `id`, `title`, `track` (an existing
   track name), `description`, `prerequisites`, `outcomes`.
2. Give it at least one post, or the build fails on the empty-series rule.

**A new track**

1. Add to `src/data/tracks.ts`: `id`, `icon`, `name`, `title`, `subtitle`,
   `blurb`, `description`, `path` steps, `accent`.
2. Give it at least one post. The Learn menu, the homepage tile and
   `/learn/<id>` all appear automatically.
3. Changing an existing track's `name` invalidates every post's `track:` and
   every `SERIES[].track`. Changing its `id` changes `/learn/<id>`.
