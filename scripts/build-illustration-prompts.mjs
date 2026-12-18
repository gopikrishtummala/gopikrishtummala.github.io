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
- 16:9 landscape, composed to read at small size in a narrow article column.
- One idea, centred and unmistakable. Leave real margins; do not fill the corners.
- Exactly one soft glow, on the emphasised element only. Everything else is flat.
- Geometry over decoration. Every shape must carry meaning.`;

const compose = b => `${HOUSE_STYLE}

WHAT THIS IMAGE MUST MAKE CLEAR:
${b.concept}

LAYOUT:
${b.composition}

IT MUST CONTAIN:
${b.elements.map(e => `- ${e}`).join("\n")}

TEXT IN THE IMAGE — render these strings EXACTLY, spelled character for character, and include NO other text anywhere in the image (no captions, no axis labels, no small print inside shapes, no title):
${b.labels.map(l => `- "${l}"`).join("\n")}
Set them in a clean geometric sans-serif. If a string will not fit legibly, make the shape bigger — never abbreviate it and never invent a shorter one.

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

const chars = prompts.reduce((n, p) => n + p.prompt.length, 0);
console.log(`Wrote ${prompts.length} prompts to illustrations/prompts.json`);
console.log(`  labels to verify by hand: ${prompts.reduce((n, p) => n + p.labels.length, 0)}`);
console.log(`  average prompt length: ${Math.round(chars / prompts.length)} chars`);
