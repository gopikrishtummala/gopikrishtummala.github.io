# gopikrishnatummala.com

A personal engineering knowledge system: learning tracks, deep dives, cheatsheets and engineering notes on machine learning, generative AI, computer vision and production ML systems.

**Live**: [gopikrishnatummala.com](https://gopikrishnatummala.com/)

## Tech stack

- **Framework**: [Astro](https://astro.build/) (static output)
- **Styling**: [Tailwind CSS v4](https://tailwindcss.com/), configured via `@tailwindcss/vite` — there is no `tailwind.config.ts`; tokens live in `src/styles/global.css`
- **Content**: Markdown/MDX in a single `blog` collection (`src/data/blog/`), plus cheatsheet pages under `src/pages/cheatsheets/`
- **Search**: [Pagefind](https://pagefind.app/), indexed at build time
- **Diagrams**: Mermaid, bundled and code-split (`src/components/Mermaid.astro`)
- **Math**: `remark-math` + `rehype-katex`
- **Theme**: originally based on [AstroPaper](https://github.com/satnaing/astro-paper)
- **Deployment**: GitHub Pages via GitHub Actions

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

The build runs `astro check` first, then Pagefind, and copies the search index into `public/` so `pnpm dev` can serve it. A fresh clone therefore has no search index until the first build.

## Fonts

Webfonts and the fonts used for OG image generation are **vendored**, not fetched from Google at runtime or at build time:

- `public/fonts/*.woff2` with `@font-face` rules in `src/styles/fonts.css` (generated — do not edit by hand)
- `src/assets/fonts/*.ttf` for satori-based OG images

Refresh them only when a weight is added or a font is swapped:

```bash
node scripts/vendor-fonts.mjs
```

## Content structure

- **Home**: overview, learning tracks, recent writing
- **Posts** (`/posts`): all articles, grouped by tag and track
- **Learn** (`/learn/<track>`): six tracks — Fundamentals, GenAI Systems, MLOps & Production, Robotics, Agentic AI, Computer Vision
- **Cheatsheets** (`/cheatsheets`): 22 quick-reference sheets in six groups
- **Interview prep** (`/interview-prep`): posts grouped by interview relevance
- **About**, **CV**, **Archives**, **Tags**, **Search**

## Writing guides

- `style.md` — the editorial contract for posts (voice, structure, formatting, diagrams)
- `writing.md` — cheatsheet-specific guide; takes precedence for `/cheatsheets`
- `editorial-roadmap.md` — in-flight content and site plans
- `REDESIGN-PLAN.md` — the redesign and Astro upgrade plan, with phase status

## Resume

`resume/` holds the LaTeX source and built PDFs. See `resume/README.md`; the built PDF is copied to `public/resume.pdf` manually.

## Contact

Links are defined in `src/constants.ts` (GitHub, LinkedIn, email).
