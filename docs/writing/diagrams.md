# Diagrams

> Source of truth: `src/components/Mermaid.astro`, `src/components/Figure.astro`,
> `src/assets/diagrams/`, and the token block in `src/styles/global.css`.

There are two ways to put a diagram in a post. Pick by how much the drawing
matters.

| | Mermaid | Authored SVG |
|---|---|---|
| Written as | a ` ```mermaid ` fence in the post | a file in `src/assets/diagrams/` |
| Layout | Mermaid decides | you decide, to the pixel |
| Cost to write | a minute | an hour or two |
| Use for | flow, sequence, hierarchy — the structural majority | the one figure that carries a post |

**Default to Mermaid.** Most diagrams are a flowchart and gain nothing from hand
placement. Reach for an authored SVG when the figure is the thing a reader
remembers: a hero that maps the whole argument, a comparison whose layout *is*
the point.

## Authored SVG

The worked example is `src/assets/diagrams/attention-evolution.svg`, rendered in
[the Transformer post](../../src/data/blog/fundamentals/transformers-attention-mechanism.mdx).

### It has to be inlined, not linked

```astro
import Figure from "@/components/Figure.astro";
import Evolution from "@/assets/diagrams/attention-evolution.svg";

<Figure caption="One line stating the takeaway.">
  <Evolution role="img" aria-label="What the figure shows." />
</Figure>
```

Astro's SVG component support inlines the file into the DOM, so
`fill="var(--accent)"` resolves against the live theme. **An `<img src="…svg">`
is a separate document and inherits nothing** — it would be locked to one theme,
which is why P6 rejected build-time Mermaid SVG for the same reason.

This is also why the post must be `.mdx`: `.md` cannot import. Changing the
extension does not change the URL — `getPath` uses the file's location, not its
suffix — so no `redirects` entry is needed.

### Colours are tokens, never hex

Exactly the Mermaid rule, for the same reason: a hex fill that reads well on
`#0b0e12` is invisible on `#f6f7f9`. Use `--foreground`,
`--secondary-foreground`, `--accent`, `--accent-soft`, `--accent-foreground`,
`--border`, `--secondary-background`, `--element-background`.

`--diagram-highlight` is a second hue (amber) for the **one** value a figure
singles out. If a diagram needs a third colour, it is usually two diagrams.

### Width, and the one real limitation

`Figure.astro` gives the panel `overflow-x: auto` and the SVG a `min-width`
(default 440px), matching how `.mermaid` already behaves.

The prose column is **553px** on desktop and about **272px** on a phone — a
ratio of two. No fixed `viewBox` is legible at both, because SVG text scales
with the drawing. So:

- **Design for ~512px wide.** That fills the desktop column at roughly 1:1.
- **Accept that phones scroll the figure sideways.** Every diagram on this site
  already does.
- A grid of panels costs the reader more scrolling than a wide flowchart does,
  so keep authored SVGs to two columns at most.

Reflowing to one column on a phone would need a second `viewBox`, i.e. a second
file. Nothing does that yet; if a figure ever justifies it, that is the shape
the solution takes.

### Accessibility

svgo's default preset strips `<title>` and `<desc>`, so the accessible name goes
on the usage as `role="img"` and `aria-label` — those are added after
optimization and survive.

### No emoji, in labels or anywhere else

Same rule as headings and Mermaid labels.
