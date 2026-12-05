# Redesign and upgrade plan

North star: **a personal engineering knowledge system that happens to be an exceptional portfolio.** The information architecture does the heavy lifting; the "Instrument Cluster" visual design reveals the content instead of distracting from it.

Three audiences, served without confusing them:
1. **ML engineers and researchers:** learning paths, diagrams, cheatsheets.
2. **Senior hiring managers:** engineering case studies, production experience.
3. **Returning readers:** new writing, a short "Engineering focus" list.

## Owner decisions

| Decision | Choice |
|---|---|
| Visual theme | Instrument Cluster: graphite ground, frosted panels used sparingly, hairline borders, large tabular numerals, small uppercase mono labels, one ice-blue accent. Original work. |
| Color modes | Dark by default, light toggle. Delete `cyber` and `academic`. |
| Scope | Redesign plus Astro 5 → 7 upgrade |
| Homepage | Series and track first; `featured` stops driving layout |
| Career timeline | Stays on the homepage only (owner request, P5). CV stays downloadable |
| Not doing | Framework rewrite, backend or accounts, custom search engine, heavy animation, Sätteri migration, analytics dashboards |

## Content model

- **Track:** a subject area (Computer Vision). Metadata in `src/data/tracks.ts`.
- **Series:** one ordered learning journey inside a track (Computer Vision Foundations). Metadata in `src/data/series.ts`: id, title, description, track, prerequisites, outcomes, related cheatsheet.
- **Post frontmatter:** `track`, optional `series_id` + `series_order`, optional `type` (`deep-dive` default, `engineering-note`, `interview`). Standalone posts stay standalone.
- **Cheatsheets:** each sheet declares its track (or `standalone`).
- Build-time checks (a script run by `pnpm build`): every post has a valid track; series orders unique and contiguous from 1; every series has a track; every track has an entry point; every cheatsheet has a valid track; internal links resolve; routes unique.

## Phases (each ends deployable)

### P0 Repo hygiene (invisible)
- Delete stale docs (`UPDATES.md`, `CLEANUP-SUMMARY.md`, `DESIGN_IMPROVEMENTS.md`, `NEON_ENHANCEMENTS_GUIDE.md`, `QUICK-START.md`, `README-PERSONAL.md`), folding anything true into `README.md`.
- Delete `old-site-backup/`, AstroPaper sample images, unused `ScrollProgress.astro`, `package-lock.json`, `.DS_Store`.
- Untrack `public/pagefind` (build output).
- Compress the 5.7 MB agentic cover to WebP.

### P1 Astro 5 → 6 (invisible)
- Remove the `slug` schema field and the `slug:` line from all posts (it always equals the filename; URLs unchanged). Rewire `getPath.ts` and `getPostsByTrack.ts` to `post.id`.
- Node 22.12+ in CI (`deploy.yml`) and `.nvmrc`; pnpm action current.
- `z` from `astro/zod`; Shiki/transformers bump; drop the Vite `@ts-ignore` workaround.
- Audit heading-ID anchor changes and responsive-image markup churn.

### P2 Astro 6 → 7 (invisible, separate PR)
- Keep the unified pipeline: `@astrojs/markdown-remark` + `processor: unified()`. Drop `remark-collapse` (one post uses it).
- Fix markup the Rust compiler rejects; set `compressHTML` deliberately.
- Pin versions, commit the lockfile. Treat compatibility (MDX, Shiki, images, satori, pagefind, check) as a release gate.

**P1–P2 acceptance test:** route list identical to the baseline (276 HTML files), KaTeX page count unchanged (23), Mermaid renders, heading `id=` diff reviewed, `astro check` clean. Any visual change is a regression.

### P3 Content metadata (navigation improves before visuals)
- `tracks.ts` and `series.ts` replace the five scattered track definitions and the slug regex. Fix "MLOps & Scale" vs "MLOps & Production". Give Fundamentals a home tile and the track-less posts a home.
- Script the `series_id`/`series_order` migration; add the build-time checks above.
- Series prev/next component (fixes cross-series and date-order jumps and the off-by-one).
- Tag cleanup: merge near-duplicates; single-use tags render as text.

### P4 Design system
- Two themes; delete the cyber/academic CSS, gradients, extra Mermaid palettes and the system-preference listener that overrides the user's choice.
- Tokens in the existing `@theme` block: ground, surface, hairline border, signal accent, type scale (tabular numerals, mono labels), one radius and one shadow scale. WCAG AA checked in both modes.
- Chrome uses tokens instead of literal `bg-white/70 dark:bg-slate-900/70`. Fold `neon-enhancements.css` into a few primitives (panel, button, reveal).
- Self-host fonts, drop unused Space Grotesk, remove the build-time Google Fonts fetch for OG images.
- Distinct, polished treatment for equations, code and diagrams.

### P5 Navigation and homepage
- Config-driven header: Learn (tracks and their series) · Posts · Cheatsheets · Projects · About · CV · Ctrl+K.
- Ctrl+K search overlay on the existing Pagefind index: grouped results, keyboard navigation, Escape to close.
- Homepage: short hero → counts (articles, cheatsheets, tracks) → track cards with real numbers and one "Start learning" action → latest writing → Engineering focus → contact.
- Track pages: hero, prerequisites, outcomes, each series as an ordered module list with read time and local-storage progress (with reset), related cheatsheets; fix the literal `**` bug.
- `/posts` as a library: filters for track, type, difficulty, series and topic; newest first; ordered view when a series is selected; keep pagination.
- `/cheatsheets` rebuilt with the shared panel primitives, cross-linked to tracks.

### P6 Post page decomposition
- Split `PostDetails.astro` (about 1,500 lines) into components and `src/scripts/`. Target under 300 lines.
- Replace the custom TOC machinery with a small build-time TOC generated from headings (sticky on wide screens).
- Mermaid: prototype build-time SVG (`rehype-mermaid`) on five representative posts, checking theme switching, large diagrams, syntax compatibility, accessibility, CI time and responsiveness. Switch only if all pass; otherwise bundle Mermaid locally instead of loading it from a CDN.
- Every article ends with a consistent block: What I'd remember, Where to go next, related cheatsheet, related engineering note.
- Remove the inline series banner in `datasets-and-dataloaders.md`.

### P7 Portfolio and polish
- `/projects`: 4–6 NDA-safe engineering case studies (problem, architecture diagram, decisions and trade-offs, bottlenecks, lessons).
- `/about` as a technical identity page: problems you like, engineering philosophy, specialties, research, production work, career timeline.
- Verify job title, employer and career claims in the hero.
- Update `docs/writing/style.md` and `docs/writing/cheatsheets.md`; a new default OG image; decide whether to keep the one-post mindmap component.

## Verification
- Per phase: `pnpm astro check && pnpm build`, plus the build-time content checks.
- Upgrade phases: route-list and HTML diffs against the baseline snapshot.
- Design phases, in dark and light at 375px and desktop width: home, `/posts`, a math post, a Mermaid post, `/learn/computer-vision`, `/cheatsheets`, `/cv`, `/404`; no console errors; Ctrl+K works everywhere.
- Before calling the redesign done: Lighthouse on the home page and one post, compared with the current live site.

## Status

- [x] P0 Repo hygiene and de-risking (commit 0c7397d). Also done early from later phases:
  - TOC machinery replaced by a build-time `ArticleToc.astro` (P6)
  - Mermaid bundled locally via `Mermaid.astro`, palette from CSS tokens; the CDN loader and four hardcoded palettes are gone (P6). The build-time SVG prototype is still optional.
  - Mindmap component and its d3/jspdf dependencies removed (P7)
  - `remark-toc` and `remark-collapse` dropped (P2)
  - Fonts vendored; OG generation no longer fetches Google Fonts; Space Grotesk dropped (P4)
  - Self-closing non-void tags fixed for the v7 compiler (P2)
  - Inline series banner in datasets-and-dataloaders removed (P6)
  - `scripts/snapshot.mjs` records per-route invariants for proving the upgrade is non-visual
- [x] P1 Astro 6 (6.4.8). Routes identical (276); KaTeX, Mermaid, Shiki and heading-id counts unchanged; all 161 diagrams on 64 pages render. Explained diffs: Prev/Next order among same-date posts (post.id now includes the folder; P3 replaces date order with series order), and Mermaid source now read from `<code>` only (the copy button label was leaking into diagram source under Astro 6 script ordering). Local `node_modules` needed a clean reinstall: stale npm-era directories shadowed Astro's zod 4.
- [x] P2 Astro 7 (7.4.14) with `processor: unified()` from `@astrojs/markdown-remark` and `compressHTML: true`. Built with no markup errors (P0 fixed them). Routes identical; KaTeX, Mermaid, Shiki and heading-id counts unchanged; 161 of 161 diagrams render. Word-count diffs are explained: Shiki 4 tokenizes Mermaid source more finely (replaced client-side anyway), and a breadcrumb class string containing `>` no longer leaks into the page as text.
- [x] P3 Content metadata. `src/data/tracks.ts` and `src/data/series.ts` drive the schema, track pages, homepage tiles and interview-prep grid (Fundamentals now has a home tile; MLOps is "MLOps & Production" everywhere; the literal `**` in learning paths is fixed). 52 posts carry `series_id`/`series_order` across 6 series; the MLOps prose was renumbered to match (old 5b became 6). Post pages use series prev/next with "Part N of M"; standalone posts step through their track. Track pages list each series in order, then standalone posts. `scripts/check-content.mjs` runs before the build and `scripts/check-links.mjs` after it (7,285 internal links OK). Tags: six synonyms merged (large-language-models→llm, systems-design→system-design, gpu-optimization→gpu, safety→ai-safety, prediction and motion-forecasting→behavior-prediction), removing five tag pages (276→271 routes). Single-use tags keep their pages but sit in a collapsed list on /tags instead of the main cloud. Cheatsheet-to-track association check is deferred to P5, when cheatsheets are rebuilt.
- [x] P4 Design system. Two themes (dark default, light); `cyber`/`academic` removed and stored values mapped to dark/light; the OS-preference listener that overrode the reader's choice is gone, and `<html>` ships `data-theme="dark"` so there is no flash. Tokens in `global.css` add `--accent-foreground` and `--label-font`; contrast measured for foreground, secondary text and accent on background and panels: dark 7.2 to 16.4, light 5.5 to 16.9 (AA everywhere). `neon-enhancements.css` replaced by `primitives.css` (panel, label, readout, btn-primary, reveal, progress-bar). Literal `bg-white/70 dark:bg-slate-900/70` chrome in 21 files now uses tokens; gradient text and glow blobs removed. Code blocks: Shiki's dual-theme colours were never applied (every block rendered monochrome); now they are, with github-light / github-dark-dimmed, a hairline panel and a language label. Display equations scroll inside their box; the post grid column uses `minmax(0, 1fr)`, which fixes posts with wide equations overflowing at 375px. Checked: 71 posts and 12 key pages have no horizontal scroll at 375px; 161 of 161 diagrams render. Fonts were already self-hosted in P0.
- [x] P5 Navigation and homepage. Header from `src/data/nav.ts` plus a Learn menu generated from tracks and series (full-width panel on phones); Tags and Archives moved to links on /posts. Ctrl+K, Cmd+K or `/` opens a search dialog on the Pagefind index with results grouped as Posts, Cheatsheets and Pages, arrow-key selection and Escape. Homepage: short hero, counts (articles, tracks, cheatsheets), six track cards with real post and series counts and a "Start learning" link to each track's first post, latest three posts, Engineering focus, contact; the career timeline moved to /about (`src/data/career.ts`, `CareerTimeline.astro`). Track pages: stats, prerequisites and outcomes per series (`series.ts`), ordered module lists with read times, a Start/Continue button, related cheatsheets, and reading progress kept in localStorage (a post counts as read at 70% scrolled) with a per-track reset. /posts keeps pagination and adds track, series, type, difficulty and topic filters held in the URL; a series filter lists parts in order. Cheatsheets: `src/data/cheatsheets.ts` gives each sheet a track (or none); the index uses the panel primitives and links to tracks; check-content fails the build if a sheet file and the list disagree. Also fixed: post cards on /posts were invisible (the reveal fade only ran on the homepage), and cards are now one click target.
- [x] P6 Post page. `PostDetails.astro` is 140 lines: `PostHeader` (chips, title, date), `SeriesRoute` (series name plus a numbered stop per part, current filled, read parts ringed), `PostEnd` (series prev/next, up to three related posts weighted by rare shared tags, and the track's cheatsheets), and `src/scripts/post.ts` (reading-progress bar, heading anchors inside the article only, Copy buttons that skip Mermaid source and sit outside `<pre>`). The 41 hand-written "Part N of M. Previous… Next…" lines and the dataloaders banner are gone; the route and end block replace them. Removed a script that stripped `#section` from URLs and forced scroll-to-top, which broke every deep link; links to a section now land on it, re-scrolling after diagrams render. The TOC was already build-time (`ArticleToc.astro`) and Mermaid already bundled locally. Build-time Mermaid (`rehype-mermaid`) was not adopted: its static SVG is either one theme or a `<picture>` keyed to the OS colour scheme, which fails the "follows the site's theme toggle" criterion, and it needs a headless browser in CI. Checked: 161 of 161 diagrams, 71 posts with no horizontal scroll at 375px, one Copy button per code block, 10,408 internal links OK.
- [x] P7 Polish. **`/projects` was dropped at the owner's request.** Draft case studies were written from the four titles in the original plan and inferred from public career history; they described system patterns rather than anything verified, so they risked creating a false impression and were deleted rather than published. The same reasoning applies to `/about`: it stays as the owner's own CV-level text, not a rewritten "technical identity" page. Anything said about the owner's work must match the CV and the existing descriptions.
  - Canonical URLs now point at the live domain. `SITE.website` was `gopikrishtummala.github.io`, which 301-redirects to `gopikrishnatummala.com`, so every canonical tag, the RSS feed and every OG image URL named a host that redirects.
  - The default OG image is the generated `/og.png` (built from `SITE.desc`) instead of the stock AstroPaper `astropaper-og.jpg`, which is deleted.
  - `docs/writing/style.md`: diagrams are checked in two themes, not four; series navigation is generated from frontmatter (`track`, `series_id`, `series_order`, `type`) and must not be hand-written, since `SeriesRoute` and `PostEnd` already render it.
  - `docs/writing/cheatsheets.md` §12: a new cheatsheet is registered in `src/data/cheatsheets.ts` with its track, not in the index page.
  - `astro check` is clean at 0 errors, 0 warnings, 0 hints (dead imports left over from P4-P6 removed).
  - The one-post mindmap component was already deleted in P0.

### Still owned by the owner

- ~~The homepage hero says "Ph.D. Computer Vision".~~ Fixed in `24fd1ff`: the hero now reads Computer Science, matching `/about`, `/cv` and `src/data/career.ts`.
- Whether `/projects` should exist at all, and if so with what content.
