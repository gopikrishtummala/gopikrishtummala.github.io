# next-article

Suggest the next post worth writing, based on what already exists and where the
gaps are.

## Usage

`/next-article [--track <track>] [--type <type>]`

Examples:
- `/next-article` — scan every track, propose the three best candidates
- `/next-article --track "GenAI Systems"` — one track only
- `/next-article --type series` — focus on finishing incomplete series

---

## Derive the inventory, don't assume it

An earlier version of this file hardcoded a per-track list of posts and gaps. It
went stale within a few months — it listed four tracks when there were six, and
knew nothing about 52 series-tagged posts. **Read the current state every time.**

| What | Where |
|---|---|
| The tracks | `src/data/tracks.ts` — `id`, `name`, and the `path` syllabus steps |
| The series | `src/data/series.ts` — `id`, `title`, `track`, `outcomes` |
| The posts | `src/data/blog/**` frontmatter: `track`, `series_id`, `series_order`, `tags`, `type` |
| The backlog | [docs/writing/roadmap.md](../../docs/writing/roadmap.md) |
| The cheatsheets | `src/data/cheatsheets.ts` |

Remember the folder and the track are independent — group by the `track:`
frontmatter, not by directory. See
[docs/architecture/overview.md](../../docs/architecture/overview.md).

---

## Steps

1. **Catalogue.** Build the real inventory from the sources above: posts per
   track, and for each series its parts in `series_order` with any hub at 0.

2. **Find the gaps.**
   - **Incomplete series** — a series whose `outcomes` in `src/data/series.ts`
     are not all covered by its existing parts, or whose last part points
     somewhere nothing exists yet.
   - **Unwritten syllabus steps** — entries in a track's `path` array with no
     post behind them.
   - **Roadmap items** — anything still unchecked in `docs/writing/roadmap.md`.
   - **Thin tracks** — a track with noticeably fewer posts than its syllabus
     implies.

3. **Rank** the candidates by:
   1. Finishing a series a reader has already started
   2. Interview relevance
   3. The author's direct experience — read `src/data/career.ts` rather than
      assuming an employer
   4. Syllabus alignment

4. **Propose the top three.** For each: working title, track, folder, whether it
   joins a series (with the `series_id` and the next free `series_order`), the
   gap it closes, and one line on the angle.

5. **On confirmation**, hand off to `/write-article`.

Propose; do not start writing until the user picks one.
