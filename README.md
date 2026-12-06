# gopikrishnatummala.com

A personal engineering knowledge system: learning tracks, deep dives, cheatsheets
and engineering notes on machine learning, generative AI, computer vision and
production ML systems.

**Live**: [gopikrishnatummala.com](https://gopikrishnatummala.com/)

99 posts · 22 cheatsheets · 7 learning tracks · 8 series

## Tech stack

- **Framework**: [Astro](https://astro.build/) 7, static output
- **Styling**: [Tailwind CSS v4](https://tailwindcss.com/) via `@tailwindcss/vite` — there is no `tailwind.config.ts`; tokens live in `src/styles/global.css`
- **Content**: Markdown/MDX in one `blog` collection (`src/data/blog/`), plus cheatsheet pages under `src/pages/cheatsheets/`
- **Search**: [Pagefind](https://pagefind.app/), indexed at build time
- **Diagrams**: Mermaid, bundled and code-split (`src/components/Mermaid.astro`)
- **Math**: `remark-math` + `rehype-katex`
- **Theme**: originally based on [AstroPaper](https://github.com/satnaing/astro-paper)
- **Deployment**: GitHub Pages via GitHub Actions, on push to `master`

## Local development

```bash
pnpm install
```

```bash
pnpm dev
```

```bash
pnpm build
```

```bash
pnpm preview
```

`pnpm build` is the gate. It runs, in order: the content checks, `astro check`,
the Astro build, the link checks, Pagefind, and a copy of the search index into
`public/`. A fresh clone therefore has no search index until the first build.

Node 24 (`.nvmrc`), pnpm 9 (the lockfile is v9).

## Documentation

Start at **[AGENTS.md](AGENTS.md)** — it routes to everything below and lists the
conventions that are easy to break.

| | |
|---|---|
| [docs/architecture/overview.md](docs/architecture/overview.md) | Repo map, routing, how URLs are derived |
| [docs/architecture/content-model.md](docs/architecture/content-model.md) | Frontmatter schema, tracks and series, the data registry |
| [docs/architecture/design-system.md](docs/architecture/design-system.md) | Tokens, primitives, theming |
| [docs/architecture/post-page.md](docs/architecture/post-page.md) | The post page, and what is generated vs authored |
| [docs/operations/build-and-deploy.md](docs/operations/build-and-deploy.md) | Build pipeline, deploy, how to verify a change |
| [docs/writing/style.md](docs/writing/style.md) | The editorial contract for posts |
| [docs/writing/cheatsheets.md](docs/writing/cheatsheets.md) | Cheatsheet guide; wins for `/cheatsheets` |
| [docs/writing/roadmap.md](docs/writing/roadmap.md) | Content backlog |
| [docs/history/redesign-plan.md](docs/history/redesign-plan.md) | The P0–P7 redesign and Astro upgrade, with what shipped and why |

## Content structure

- **Home**: overview, learning tracks, latest writing, career timeline
- **Posts** (`/posts`): the full library, filterable by track, series, type, difficulty and topic
- **Learn** (`/learn/<track>`): seven tracks — Fundamentals, GenAI Systems, MLOps & Production, Robotics, Agentic AI, Computer Vision, ML System Design
- **Cheatsheets** (`/cheatsheets`): 22 quick-reference sheets
- **Interview prep** (`/interview-prep`): posts grouped by interview relevance
- **About**, **CV**, **Archives**, **Tags**, **Search**

## Fonts

Webfonts and the fonts used for OG image generation are **vendored**, not fetched
from Google at runtime or at build time:

- `public/fonts/*.woff2` with `@font-face` rules in `src/styles/fonts.css` (generated — do not edit by hand)
- `src/assets/fonts/*.ttf` for satori-based OG images

Refresh them only when a weight is added or a font is swapped:

```bash
node scripts/vendor-fonts.mjs
```

## Resume

`resume/` holds the LaTeX source and built PDFs. See `resume/README.md`; the built PDF is copied to `public/resume.pdf` manually.

## Contact

Links are defined in `src/constants.ts` (GitHub, LinkedIn, email).
