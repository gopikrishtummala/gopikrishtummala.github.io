# Build, deploy and verification

> **Source of truth:** `package.json` scripts, `astro.config.ts`,
> `.github/workflows/deploy.yml`, `scripts/*.mjs`.

## Commands

```bash
pnpm dev          # localhost:4321
pnpm build        # the full gate — see below
pnpm preview      # serve dist/
pnpm lint         # eslint (currently failing, see Known issues)
pnpm format       # prettier --write .
```

## The build is the gate

`pnpm build` is five stages chained with `&&`, so the first failure stops
everything:

```mermaid
flowchart LR
  A["check-content.mjs<br/><i>relational rules</i>"] --> B["astro check<br/><i>types</i>"]
  B --> C["astro build<br/><i>→ dist/</i>"]
  C --> D["check-links.mjs<br/><i>every internal link</i>"]
  D --> E["pagefind --site dist"]
  E --> F["cp -r dist/pagefind public/"]
```

| Stage | What it catches |
|---|---|
| `check-content.mjs` | Relational content errors a per-file schema cannot see — unknown track, duplicate `series_order`, gap in a series, track/series mismatch, empty track, duplicate URL, cheatsheet file and registry out of step. Runs *before* Astro so a content bug never costs a full build. |
| `astro check` | Types across `.astro` and `.ts`. Should be **0 errors, 0 warnings, 0 hints**. |
| `astro build` | The static site into `dist/`. |
| `check-links.mjs` | Every internal link in `dist/` resolves, including `#fragment` targets. ~10,500 links. |
| `pagefind` | Builds the search index. |
| `cp` | Copies the index back into `public/` so `pnpm dev` has search. |

That last step is why **`public/pagefind/` reappears after every build**. It is
gitignored build output; a fresh clone has no search index until you build once.

---

## Two config settings that must not be removed

Both are **Astro 7 default overrides** in `astro.config.ts`, not boilerplate.

```ts
markdown: { processor: unified({ remarkPlugins: [remarkMath],
                                 rehypePlugins: [rehypeKatex] }) }
```

Astro 7 defaults to the **Sätteri** processor, which does not run remark or
rehype plugins. Drop this and every equation on the site silently stops
rendering — 1,358 KaTeX spans become raw `$$`. Nothing errors; the build is
green and the maths is gone.

```ts
compressHTML: true   // Astro 7 defaults to "jsx"
```

The `'jsx'` default drops whitespace between adjacent inline elements, which
mangles runs like the footer's `<span>` / `&nbsp;|&nbsp;`.

Also worth knowing:

- `shikiConfig.defaultColor: false` — Shiki emits **no colours**, only
  `--shiki-light` / `--shiki-dark` variables consumed by `typography.css`.
- `optimizeDeps.exclude: ["@resvg/resvg-js"]` — native binding, must not be
  pre-bundled.
- KaTeX CSS is loaded from jsDelivr **with an SRI hash** in `Layout.astro`.
  Bumping the KaTeX version means updating the `integrity` attribute too.

---

## Verification: `scripts/snapshot.mjs`

**This repo has no test suite. The snapshot is the safety net.** It is how the
Astro 5 → 6 → 7 upgrade was proved non-visual, and it belongs in any change that
is supposed to leave the output alone.

```bash
node scripts/snapshot.mjs dist > before.csv
# ...make the change, rebuild...
node scripts/snapshot.mjs dist > after.csv
diff before.csv after.csv
```

One CSV row per route, with counts chosen to survive whitespace and CSS-class
churn: `katex_spans`, `mermaid_blocks`, `shiki_blocks`, `shiki_diff_marks`,
`shiki_filename_marks`, `h2_ids`, `h3_ids`, `internal_post_links`, `body_words`.

Current baseline:

| Metric | Value |
|---|---|
| Routes | 273 |
| KaTeX spans | 1,358 |
| Mermaid blocks | 164 |
| Shiki blocks | 190 |
| h2 ids | 1,005 |
| Internal links checked | 10,507 |

If `rehype-katex` ever stops running, `katex_spans` drops to zero across every
maths route in one line of diff — which a raw HTML diff would drown in noise.

Two columns are currently always zero or constant and will not detect anything:
`shiki_diff_marks` (no post uses diff notation) and `shiki_filename_marks` (no
post uses `file=` meta; the count simply tracks the number of `<pre>` elements).

---

## Deploy

`.github/workflows/deploy.yml`, on push to **`master`** (not `main`) or manual
dispatch.

```mermaid
flowchart LR
  P["push to master"] --> CO["checkout"]
  CO --> N["setup-node<br/><i>node-version-file: .nvmrc → 24</i>"]
  N --> PM["pnpm/action-setup<br/><i>version: 9</i>"]
  PM --> I["pnpm install --frozen-lockfile"]
  I --> B["pnpm run build"]
  B --> NJ["touch dist/.nojekyll"]
  NJ --> UP["upload-pages-artifact — dist/"]
  UP --> D["deploy-pages"]
```

There is **no separate CI job** — no test, lint or `format:check` step. The
content and link checks run only because they are inside the `build` script.

**The custom domain comes from the GitHub Pages settings**, not from the repo.
The root `CNAME` file holds the right domain but nothing copies it into `dist/`,
so it has no effect under this workflow. `gopikrishtummala.github.io`
301-redirects to `gopikrishnatummala.com`; `SITE.website` in `src/config.ts`
must name the live domain or every canonical tag points at a redirect.

---

## Fonts are vendored

Nothing is fetched from Google at runtime **or at build time** — a network blip
used to fail the whole deploy.

- `public/fonts/*.woff2` + `src/styles/fonts.css` (**generated**) — the webfonts
- `src/assets/fonts/*.ttf` — IBM Plex Mono, read from disk by satori for OG
  images only, never by the browser

Two unrelated pipelines. Refresh both with:

```bash
node scripts/vendor-fonts.mjs
```

Only when a weight is added or a font swapped. Never hand-edit `fonts.css`.

---

## Scripts

| Script | Purpose |
|---|---|
| `check-content.mjs` | Pre-build relational content rules. Needs Node ≥ 22.18 — it imports the `.ts` data files via type stripping. |
| `check-links.mjs` | Post-build internal link and fragment resolution. |
| `snapshot.mjs` | Build-output invariants, above. |
| `vendor-fonts.mjs` | Re-vendor webfonts and OG fonts. |
| `download-icons.sh` | One-off fetch of organization logos. Not wired into any npm script. |

---

## Known issues

1. **`pnpm lint` fails with 18 errors** and is not run in CI. 15 are
   `no-console` in `scripts/*.mjs` — CLI tools that are meant to print — so the
   eslint config needs an override for `scripts/`, rather than the code being
   wrong.
2. **Three Node floors disagree**: `.nvmrc` says 24, `engines` says `>=22.23.4`,
   `check-content.mjs` needs ≥ 22.18. There is no `packageManager` field, so
   corepack can pick a different pnpm major than CI's 9 (the lockfile is v9, so
   pnpm 8 cannot install at all).
3. **`docker-compose.yml` runs `npm run dev`** in a pnpm-only repo with no
   `package-lock.json`.
4. **The root `CNAME` is vestigial** — see Deploy above.
5. CI actions still target Node 20 (`checkout@v4`, `setup-node@v4`,
   `pnpm/action-setup@v4`) and are force-run on Node 24. They work, but the
   deprecation warning will eventually become a failure.
