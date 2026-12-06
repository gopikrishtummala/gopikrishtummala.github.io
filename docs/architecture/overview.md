# Repo overview

> **Source of truth:** `astro.config.ts`, `src/pages/**`, `src/utils/getPath.ts`.

A static Astro 7 site — no server, no database, no auth. Everything is built at
`pnpm build` and served as files from GitHub Pages.

| | |
|---|---|
| Framework | Astro 7.4.14 (static output), forked from AstroPaper 5.5.0 |
| Styling | Tailwind v4 via `@tailwindcss/vite` — **no `tailwind.config.ts`**; tokens live in `src/styles/global.css` |
| Content | One `blog` collection + 22 static cheatsheet pages |
| Search | Pagefind, indexed at build |
| Diagrams | Mermaid, bundled and code-split |
| Maths | `remark-math` + `rehype-katex` |
| Deploy | GitHub Pages on push to **`master`** |
| Path alias | `@/*` → `./src/*` |

---

## The two namespaces

**This is the most confusing thing in the repo, so read it once.** A post's
folder and its track are unrelated.

```mermaid
flowchart LR
  F["src/data/blog/<b>interview-prep</b>/foo.md"]
  F -->|folder decides| U["/posts/<b>interview-prep</b>/foo"]
  F -->|<code>track:</code> frontmatter decides| T["Appears under<br/><b>/learn/fundamentals</b>"]
```

There are **10 content folders and 7 tracks**, and they do not line up:

| Folder | Posts | `track:` values inside |
|---|---|---|
| `agentic-ai/` | 10 | Agentic AI |
| `computer-vision/` | 11 | Computer Vision **and** GenAI Systems |
| `fundamentals/` | 6 | Fundamentals |
| `generative-ai/` | 14 | GenAI Systems |
| `interview-prep/` | 3 | **Fundamentals** |
| `mlops/` | 13 | MLOps & Production |
| `personality-development/` | 2 | none — `type: personal` |
| `research/` | 1 | none — `type: personal` |
| `robotics/` | 12 | Robotics |

So: the folder is the **URL**, the `track:` frontmatter is the **taxonomy**.
Moving a post between folders changes its URL and needs a redirect. Changing its
`track:` only changes where it is listed.

`_releases/` and `examples/` are staging directories, excluded twice over — by
the loader glob `**/[^_]*.{md,mdx}` and again by `getPath`'s `_`-segment filter.

---

## How a URL is derived

`src/utils/getPath.ts`. The URL comes from the **file location** — never from
the title, and never from a `slug` field (there isn't one).

```
src/data/blog/<folder>/<file>.md   →   /posts/<slugified-folder>/<file>
```

`getPath()` strips `BLOG_PATH`, drops empty segments, drops any segment starting
with `_`, drops the filename segment, kebab-cases what remains, and appends the
last segment of the entry `id` as the slug. `getPostPath(post)` is the wrapper
used everywhere; it throws on a null post.

**Consequence:** renaming a post file changes its URL. That is why
`astro.config.ts` carries seven redirects — the Computer Vision series was
renumbered (two early modules inserted, shifting 2→4 … 8→10), and each rename
moved a live URL. Changing `series_order` does *not* change a URL; that
separation is the whole point of keeping order in frontmatter.

---

## Routes

| File | URL |
|---|---|
| `index.astro` | `/` — hero, counts, track tiles, latest posts, engineering focus, career timeline |
| `about.md` | `/about` |
| `cv/index.astro` | `/cv` |
| `404.astro` | `/404` |
| `search.astro` | `/search` — full-page Pagefind UI |
| `posts/[...page].astro` | `/posts`, `/posts/2`, … paginated, plus a JSON library for client-side filters |
| `posts/[...slug]/index.astro` | `/posts/<folder>/<slug>` — one per non-draft post |
| `posts/[...slug]/index.png.ts` | per-post OG image |
| `learn/[track]/index.astro` | `/learn/<track.id>` — one per track |
| `cheatsheets/index.astro` | `/cheatsheets` |
| `cheatsheets/<id>.md` × 22 | `/cheatsheets/<id>` |
| `tags/index.astro` | `/tags` — tags with count ≥ 2; the long tail is collapsed |
| `tags/[tag]/[...page].astro` | `/tags/<tag>`, `/tags/<tag>/2`, … |
| `interview-prep/index.astro` | `/interview-prep` — bucketed by `interview_relevance` |
| `archives/index.astro` | `/archives` |
| `og.png.ts` · `rss.xml.ts` · `robots.txt.ts` | `/og.png`, `/rss.xml`, `/robots.txt` |

273 routes total.

---

## `src/` layout

| Directory | What's in it |
|---|---|
| `components/` | 22 `.astro` components. The post-page ones are described in [post-page.md](post-page.md); the rest are chrome (`Header`, `Footer`, `Card`, `Tag`, `Breadcrumb`, `Pagination`, `SearchModal`, `Socials`, `ShareLinks`, `OrgIcon`). |
| `layouts/` | `Layout.astro` (the HTML shell: meta, OG, JSON-LD, view transitions, theme script), `Main.astro` (generic inner page), `PostDetails.astro`, `AboutLayout.astro`, `CheatsheetLayout.astro`. |
| `pages/` | Routes, as above. |
| `data/` | `blog/**` content plus the five registry files — see [content-model.md](content-model.md). |
| `utils/` | Path, sorting, filtering and OG helpers — table below. |
| `scripts/` | Client-side TS: `post.ts` (progress bar, heading anchors, copy buttons), `progress.ts` (read tracking in `localStorage`), `reveal.ts` (scroll fade-in). |
| `styles/` | `global.css` (tokens), `primitives.css`, `typography.css`, `fonts.css` (**generated**). See [design-system.md](design-system.md). |
| `assets/` | `icons/*.svg` (imported as components, optimised at build), `images/`, and `fonts/*.ttf` — used **only** by satori for OG images, never by the browser. |

### `src/utils/`

| File | Purpose |
|---|---|
| `getPath.ts` | Derive a post's URL from its file location |
| `slugify.ts` | `slugifyStr` / `slugifyAll` via `lodash.kebabcase` |
| `postFilter.ts` | The publish gate: drops drafts, and outside dev, posts scheduled further ahead than `SITE.scheduledPostMargin` |
| `getSortedPosts.ts` | `postFilter` + newest-first by `modDatetime ?? pubDatetime` |
| `getPostsByTrack.ts` | The series engine: `getSeriesPosts`, `getSeriesContext`, `getSeriesGroups`, `getPostsByTrack` |
| `getPostsByTag.ts` · `getUniqueTags.ts` | Tag pages and the tag cloud with counts |
| `getPostsByInterviewType.ts` | `/interview-prep` buckets |
| `getPostsByGroupCondition.ts` | Generic group-by, used by `/archives` |
| `generateOgImages.ts` | satori → `@resvg/resvg-js` PNG |
| `loadGoogleFont.ts` | Reads the vendored IBM Plex Mono TTFs **from disk** — never the network |
| `transformers/fileName.js` | Shiki transformer for `file="…"` labels |
| `og-templates/` | satori JSX templates for post and site OG cards |

---

## Top-level files worth knowing

| Path | What it is |
|---|---|
| `CNAME` (root) | **Vestigial.** Holds the right domain, but nothing copies it into `dist/`, so it has no effect under the Actions deploy. The live domain comes from the GitHub Pages settings. Moving it to `public/CNAME` would make it durable. |
| `Dockerfile` | Multi-stage build → nginx. Not used by CI. |
| `docker-compose.yml` | Dev container. **Runs `npm run dev`** in a pnpm-only repo with no `package-lock.json`; likely broken. |
| `scripts/download-icons.sh` | One-off `curl` fetcher for the organization logos. Not wired into any npm script. |
| `leetcode-neetcode150/` | Private interview-prep reference, 4 markdown files. Not part of the site build and explicitly "not published on website". |
| `resume/` | LaTeX source and built PDFs; `public/resume.pdf` is copied over **by hand**. See `resume/README.md`. |
| `public/pagefind/` | Gitignored build output. `pnpm build` copies `dist/pagefind` back here so `pnpm dev` has a search index; a fresh clone has none until the first build. |
