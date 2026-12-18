# Generated illustrations

> Source of truth: `illustrations/briefs.json`,
> `scripts/build-illustration-prompts.mjs`, `scripts/generate-illustrations.mjs`.
> For hand-authored SVG and Mermaid, see [diagrams.md](diagrams.md).

A hero illustration that maps a whole post, rendered by Nano Banana (Gemini 3
Pro Image) from a brief written here. One image per post, at the top, doing the
job the SVG does on the Transformer post — but for the posts where hand-drawing
one is not worth two hours.

## Where this sits among the three options

| | Mermaid | Generated illustration | Authored SVG |
|---|---|---|---|
| Cost | a minute | a prompt + verification | an hour or two |
| Follows the theme toggle | yes | **no** — raster, one background | yes |
| Text is trustworthy | yes | **no** — must be checked | yes |
| Layout control | none | loose | exact |
| Use for | structure: flow, sequence, hierarchy | the conceptual overview of a deep post | the one figure a post is built around |

Mermaid stays the default. 89 of 100 posts already open with an
**"The idea in one picture"** section and every one of them has a Mermaid
diagram in it — that section is not the gap.

## The shortlist rule

A post earns a generated illustration when **both** hold:

1. The concept is deep enough that a flowchart loses it — a transformation,
   a space, a trade-off, a progression. Not a list of components.
2. Either it has no `## The idea in one picture` section at all, or it is a
   series hub where one image has to stand for ten posts.

Everything currently in `illustrations/briefs.json` meets that. Personal posts
(`book-recommendations`, `tongue-twister-practice-sheet`,
`phd-research-publications`) are deliberately excluded — illustration would
read as padding.

## House style

Every brief inherits this, so the set looks like one series. It lives in
`HOUSE_STYLE` in `scripts/build-illustration-prompts.mjs`; change it there, not
per brief.

**Palette** — tuned to the site's dark tokens so the figure sits in the page
rather than on it:

| Role | Hex | Site token it echoes |
|---|---|---|
| Background | `#0f1620` | `--background` |
| Primary accent | `#5cc8ff` | `--accent` (dark) |
| Highlight — one idea only | `#f0b429` | `--diagram-highlight` (dark) |
| Structure / inactive | `#9aa7b4` | `--secondary-foreground` |
| Text | `#e6edf3` | `--foreground` |

**Form.** Flat technical-editorial vector. Thin strokes, generous space, a
single soft glow on the focal element and nowhere else. 16:9, 2K.

**Banned**, because they are what an image model reaches for unprompted: 3D
renders, photorealism, glowing brains, humanoid robots, circuit-board motifs,
neon grids, lens flare, floating holographic cubes, stock-photo people, emoji.

### The theme problem, stated plainly

These are raster. The site has two themes. An image cannot follow the toggle.

The fix is to make every image a **self-contained dark panel** — then on the
light theme it reads as a deliberate dark figure card, the way a photograph
would, rather than as a broken diagram. That is why the background hex is fixed
across the whole set and why `--illustration-frame` gives it a border that
matches the surrounding panel in both themes.

If a figure needs to dissolve into the page background, it is an SVG, not this.

## Text inside the image

**This is where it goes wrong.** The reference that started this had a box
labelled `Cy` under `Kalman` — a word-shaped object where a term should be.

Rules:

- **Every label is supplied verbatim** in the brief's `labels` array. The model
  is told to render those strings and no others.
- **Ten labels maximum.** Accuracy falls off with density.
- **No equations.** The model garbles notation and a wrong exponent on a
  technical post is worse than no figure. If a formula belongs in the image, the
  post can carry it in HTML next to the figure, or the figure should be an SVG.
- **Check every character before shipping.** No script can do this for you —
  `generate-illustrations.mjs` prints each image's label list as it writes the
  file so you can read them side by side.

A label the model renders wrongly is not a style problem, it is a factual error
with your name on it. Regenerate, or drop the label.

## Workflow

```bash
pnpm illustrations:prompts                            # briefs.json -> prompts.json
GEMINI_API_KEY=... node scripts/generate-illustrations.mjs --dry-run
GEMINI_API_KEY=... node scripts/generate-illustrations.mjs --only variational-autoencoders-from-compression-to-creation
GEMINI_API_KEY=... node scripts/generate-illustrations.mjs        # the whole shortlist
```

Images land in `src/assets/illustrations/<slug>.png`. Nothing is wired into a
post until you add the frontmatter:

```yaml
illustration: ./path/to/slug.png
illustration_alt: What the figure shows, for a reader who cannot see it.
illustration_caption: One line stating the takeaway.
```

`PostDetails.astro` renders it under the header when present, so a post stays
`.md` — no `.mdx` conversion, unlike an authored SVG.

## Cost and the model

`gemini-3-pro-image` (Nano Banana Pro) is the one to use: it is the model that
holds short labels without garbling them. `gemini-3.1-flash-image` is cheaper
and noticeably worse at text, which is the one thing that matters here.

### Keeping eighteen images looking like one series

The model is **not deterministic** and this API exposes **no seed**, so the same
prompt twice gives two different images. Identical output is not the goal;
consistent *style* is. Three things get you there, in order of strength:

1. **Pass an approved image as a style anchor.** Once one image is right, feed
   it back on every later call:

   ```bash
   node scripts/generate-illustrations.mjs --only <slug> \
     --reference src/assets/illustrations/variational-autoencoders-from-compression-to-creation.png
   ```

   The script prepends an instruction to copy the visual language and
   explicitly **not** the subject, layout or labels. In the Gemini app, attach
   the approved PNG and say the same thing. `--reference` is repeatable; two or
   three anchors is the useful range.
2. **The shared `HOUSE_STYLE` block**, which every prompt already inherits.
3. **Look at them together.** Style drift is invisible one image at a time and
   obvious in a row. Open `src/assets/illustrations/` in a grid view before you
   wire any of them into posts.

Budget for **three or four generations per post**. First output is usually
close but has one wrong label or one banned motif. That is normal and is why
the briefs are specific.

## Verification checklist

Before a generated image ships:

- [ ] Every label matches the brief's `labels` array, character for character.
- [ ] No invented text anywhere, including small print inside shapes.
- [ ] Nothing from the banned list crept in.
- [ ] It reads at 553px wide, the real prose column — not just at full size.
- [ ] It does not contradict the post. A figure that shows four stages where the
      post argues three is worse than nothing.
- [ ] It teaches the concept, not the author. These figures illustrate public
      ML ideas; the `AGENTS.md` rule about the owner's work still governs any
      figure that depicts a project, a result or a system he built.

Because these are teaching figures, label accuracy matters *more* here than it
would on decoration. A reader who cannot yet tell the difference is exactly who
the picture is for, so they cannot catch the error for you.
