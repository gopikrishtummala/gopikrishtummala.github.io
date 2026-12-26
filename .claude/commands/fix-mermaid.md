# fix-mermaid

Audit and rewrite the Mermaid diagrams in a post so they are readable at page
width and correct in both themes.

## Usage

`/fix-mermaid <file-path>`

Example: `/fix-mermaid src/data/blog/mlops/vllm-trilogy-of-modern-llm-scaling.md`

---

## How diagrams are rendered here

`src/components/Mermaid.astro` renders every ` ```mermaid ` fence client-side.
Two consequences that drive every rule below:

1. **Colours come from the site's CSS custom properties at runtime**, resolved
   when the diagram renders and re-resolved when the reader toggles the theme.
   There is no colour table to keep in sync.
2. **Never put `style` directives or hex colours in a diagram.** A hardcoded
   fill ignores the theme and will be unreadable in one of the two. Mermaid's
   own parser also rejects the `color-mix()` values the tokens use, which is why
   the component resolves them through a probe element first.

There are **two themes, dark and light**. `cyber` and `academic` were deleted.
Background on this: [docs/architecture/post-page.md](../../docs/architecture/post-page.md)
and [docs/architecture/design-system.md](../../docs/architecture/design-system.md).
The editorial rules live in [docs/writing/style.md](../../docs/writing/style.md)
under "Working with diagrams" and win over anything here.

---

## Steps

1. Read the file and find every ` ```mermaid ` block.
2. Audit each one against the rules below.
3. Rewrite the problems. **Never delete a diagram to satisfy a rule** — a
   diagram usually carries information the prose does not. Restyle it, split it,
   or move a fact into the caption.
4. Add an italic caption to any diagram missing one.
5. Report what changed, per diagram.

---

## Rules

### Colour
- **No `style` lines, no `classDef` with hex, no `fill:`/`stroke:` colours.**
  Remove them; the tokens handle it.
- **No emoji** in node or subgraph labels.

### Labels
- Max ~35 characters per line. Break with `<br/>`, not `\n`.
- Quote any label containing punctuation, parentheses or a line break.
- Sentence case, short, plain words.

### Direction and size
- Prefer `flowchart TB`. A chart more than about five boxes wide shrinks its
  text to nothing at page width — this is the most common real defect.
- Use `direction TB` inside wide subgraphs.
- More than ~20 nodes is usually two diagrams, or one diagram plus a short list.
- Give every subgraph a short descriptive title.

### Shapes
| Syntax | Meaning |
|---|---|
| `[text]` | process step |
| `(text)` | data or state |
| `{text}` | decision |
| `[(text)]` | storage |
| `((text))` | start or end |
| `[/text/]` | input or output |

### Caption
Every diagram is followed by an italic caption that states the **takeaway**, not
a restatement of the labels:

```markdown
*Figure 2: the queue is the only place backpressure can be applied.*
```

### Renderability
Avoid colons and special characters in Gantt task names; quote labels with
punctuation.

---

## Verify

```bash
pnpm build
pnpm preview
```

Open the post and check every diagram **in both themes** — toggle with the
header button. Confirm no diagram overflows horizontally at 375px.
