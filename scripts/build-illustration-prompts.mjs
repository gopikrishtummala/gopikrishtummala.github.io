#!/usr/bin/env node
/**
 * illustrations/briefs.json  ->  illustrations/prompts.json
 *
 * Composes one full Nano Banana prompt per brief by prepending the shared house
 * style. Edit the house style HERE, never in a brief — that is what keeps
 * eighteen images looking like one series.
 *
 * Usage: node scripts/build-illustration-prompts.mjs
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const BRIEFS = join(root, "illustrations", "briefs.json");
const OUT = join(root, "illustrations", "prompts.json");

/** Hex values mirror the site's dark tokens — see docs/writing/generated-illustrations.md. */
export const PALETTE = {
  background: "#0f1620",
  accent: "#5cc8ff",
  highlight: "#f0b429",
  structure: "#9aa7b4",
  text: "#e6edf3",
};

const BANNED = [
  "3D renders or photorealism of any kind",
  "glowing brains, neurons, or humanoid robots",
  "circuit-board traces, neon grids, or cyberpunk styling",
  "lens flare, bokeh, or floating holographic cubes",
  "stock-photo people, hands, or office scenes",
  "emoji, watermarks, logos, or signatures",
  "drop shadows and gradients other than the single permitted glow",
];

export const HOUSE_STYLE = `A flat, technical editorial illustration for an engineering article. Vector-poster style: clean geometry, thin confident strokes, generous negative space, no clutter.

PALETTE — use these and nothing else:
- Background, filling the entire frame: ${PALETTE.background}
- Primary accent for the active or modern element: ${PALETTE.accent}
- Highlight, reserved for exactly ONE idea in the image: ${PALETTE.highlight}
- Structure, inactive parts and connecting lines: ${PALETTE.structure}
- Any text: ${PALETTE.text}

COMPOSITION RULES:
- 16:9 landscape, composed to read at 550 pixels wide in a narrow article column. Anything that would be illegible at that width does not belong in the image.
- FILL THE FRAME. The artwork must occupy at least 90% of the canvas width and 85% of its height, with only a thin even margin. Do not float a small composition in the middle of a large empty background and do not leave a whole empty third anywhere.
- One idea, unmistakable. Make the shapes large.
- Exactly ONE soft glow in the entire image, on a single element. If that element repeats, glow only the first one. Everything else is completely flat.
- Geometry over decoration. Every shape must carry meaning.`;

const compose = b => `${HOUSE_STYLE}

WHAT THIS IMAGE MUST MAKE CLEAR:
${b.concept}

LAYOUT:
${b.composition}

IT MUST CONTAIN:
${b.elements.map(e => `- ${e}`).join("\n")}

TEXT IN THE IMAGE — the following list is the COMPLETE set of text in this image. Render each string exactly, spelled character for character:
${b.labels.map(l => `- "${l}"`).join("\n")}
There must be NO other text anywhere in the image. This specifically includes: titles, captions, axis labels, legends, keys, units, numbers, row names, and TABLE OR COLUMN HEADERS. If the image contains a table, chart or grid, its headers and cells must be left EMPTY — draw the structure, not its contents. Inventing a plausible-sounding label is the single worst thing you can do here.
Set the labels in a clean geometric sans-serif, large enough to read at 550 pixels wide. If a string will not fit, make the shape bigger — never abbreviate it and never substitute a shorter word.

APPLY THE HIGHLIGHT COLOUR (${PALETTE.highlight}) TO:
${b.highlight}

DO NOT INCLUDE:
${[...b.avoid, ...BANNED].map(a => `- ${a}`).join("\n")}`;

const { briefs } = JSON.parse(readFileSync(BRIEFS, "utf8"));

const seen = new Set();
for (const b of briefs) {
  if (seen.has(b.slug)) throw new Error(`duplicate slug: ${b.slug}`);
  seen.add(b.slug);
  for (const k of ["concept", "composition", "elements", "labels", "highlight", "avoid"]) {
    if (!b[k] || b[k].length === 0) throw new Error(`${b.slug}: missing ${k}`);
  }
  if (b.labels.length > 10) throw new Error(`${b.slug}: ${b.labels.length} labels, max 10`);
}

const prompts = briefs.map(b => ({
  slug: b.slug,
  tier: b.tier,
  out: `src/assets/illustrations/${b.slug}.png`,
  labels: b.labels,
  prompt: compose(b),
}));

writeFileSync(OUT, `${JSON.stringify({ model: "gemini-3-pro-image", aspectRatio: "16:9", imageSize: "2K", prompts }, null, 2)}\n`);

// --print <slug>: dump one prompt alone, ready to paste into the Gemini app.
const printIdx = process.argv.indexOf("--print");
if (printIdx > -1) {
  const slug = process.argv[printIdx + 1];
  const hit = prompts.find(p => p.slug === slug);
  if (!hit) {
    console.error(`No brief for "${slug}". Available:\n${prompts.map(p => `  ${p.slug}`).join("\n")}`);
    process.exit(1);
  }
  console.log(hit.prompt);
  process.exit(0);
}

// A human-usable companion to prompts.json: one section per post, each prompt
// in a fenced block to copy into the Gemini app, plus the labels to check and
// the exact filename to save as.
const MD = join(root, "illustrations", "prompts.md");
const md = [
  "# Illustration prompts",
  "",
  "Generated by `scripts/build-illustration-prompts.mjs` — do not edit this file;",
  "edit `illustrations/briefs.json` and rebuild.",
  "",
  `Model: **${"gemini-3-pro-image"}** (Nano Banana Pro) · 16:9 · 2K`,
  "",
  "For each post: copy the prompt into the Gemini app, generate, then **check every",
  "label in the list against the image** before saving. Save the download to the",
  "exact path given — that is where the site expects it.",
  "",
  "## Progress",
  "",
  ...prompts.map(p => `- [ ] [${p.slug}](#${p.slug})`),
  "",
  "---",
  "",
  ...prompts.flatMap(p => [
    `## ${p.slug}`,
    "",
    `**Save as:** \`${p.out}\``,
    "",
    `**Labels to verify (${p.labels.length}) — the image must contain these and no other text:**`,
    "",
    ...p.labels.map(l => `- \`${l}\``),
    "",
    "<details><summary>Prompt</summary>",
    "",
    "```text",
    p.prompt,
    "```",
    "",
    "</details>",
    "",
    "---",
    "",
  ]),
].join("\n");
writeFileSync(MD, `${md}\n`);

const chars = prompts.reduce((n, p) => n + p.prompt.length, 0);
console.log(`Wrote ${prompts.length} prompts to illustrations/prompts.json and prompts.md`);
console.log(`  labels to verify by hand: ${prompts.reduce((n, p) => n + p.labels.length, 0)}`);
console.log(`  average prompt length: ${Math.round(chars / prompts.length)} chars`);
