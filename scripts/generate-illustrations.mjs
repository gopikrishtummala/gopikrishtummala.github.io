#!/usr/bin/env node
/**
 * Bulk-generate post illustrations with Nano Banana (Gemini 3 Pro Image).
 *
 *   node scripts/build-illustration-prompts.mjs            # always run this first
 *   GEMINI_API_KEY=... node scripts/generate-illustrations.mjs --dry-run
 *   GEMINI_API_KEY=... node scripts/generate-illustrations.mjs --only <slug>
 *   GEMINI_API_KEY=... node scripts/generate-illustrations.mjs            # everything missing
 *
 * Flags:
 *   --dry-run   print what would be sent, call nothing, spend nothing
 *   --only <s>  one slug (repeatable)
 *   --force     regenerate even if the PNG already exists
 *   --model <m> override the model id
 *   --delay <ms> pause between calls (default 4000)
 *   --reference <path>  an approved PNG passed as a style anchor (repeatable).
 *                       Image models are not deterministic and this API exposes
 *                       no seed, so this is the only real lever on making
 *                       eighteen images look like one series.
 *
 * Existing files are skipped unless --force, so a re-run after a failure costs
 * only the images that are actually missing.
 *
 * NOTHING IS WIRED INTO A POST AUTOMATICALLY. Look at every image and check
 * every label against the brief before adding the frontmatter — see
 * docs/writing/generated-illustrations.md.
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const PROMPTS = join(root, "illustrations", "prompts.json");
const ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models";

const argv = process.argv.slice(2);
const has = f => argv.includes(f);
const val = (f, d) => (argv.indexOf(f) > -1 ? argv[argv.indexOf(f) + 1] : d);
const all = f => argv.reduce((a, v, i) => (argv[i - 1] === f ? [...a, v] : a), []);

const dryRun = has("--dry-run");
const force = has("--force");
const only = all("--only");
const delay = Number(val("--delay", 4000));
const references = all("--reference");

if (!existsSync(PROMPTS)) {
  console.error("illustrations/prompts.json is missing. Run:\n  node scripts/build-illustration-prompts.mjs");
  process.exit(1);
}

const spec = JSON.parse(readFileSync(PROMPTS, "utf8"));
const model = val("--model", spec.model);
const key = process.env.GEMINI_API_KEY;

if (!dryRun && !key) {
  console.error("GEMINI_API_KEY is not set. Export it, or pass --dry-run.");
  process.exit(1);
}

let queue = spec.prompts;
if (only.length) {
  queue = queue.filter(p => only.includes(p.slug));
  const missing = only.filter(s => !spec.prompts.some(p => p.slug === s));
  if (missing.length) {
    console.error(`No brief for: ${missing.join(", ")}`);
    process.exit(1);
  }
}

const refParts = references.map(r => {
  const path = join(root, r);
  if (!existsSync(path)) {
    console.error(`Reference image not found: ${r}`);
    process.exit(1);
  }
  return {
    inlineData: {
      mimeType: r.endsWith(".jpg") || r.endsWith(".jpeg") ? "image/jpeg" : "image/png",
      data: readFileSync(path).toString("base64"),
    },
  };
});

const STYLE_ANCHOR =
  "The attached image or images are APPROVED examples of the house style for this series. " +
  "Match their palette, stroke weight, label typography, density and overall feel exactly. " +
  "Do NOT copy their subject matter, layout or labels — only the visual language. " +
  "The new image must illustrate the subject described below.";

mkdirSync(join(root, "src", "assets", "illustrations"), { recursive: true });

const skipped = [];
if (!force) {
  const before = queue.length;
  queue = queue.filter(p => !existsSync(join(root, p.out)));
  if (before !== queue.length) skipped.push(before - queue.length);
}

console.log(`model      ${model}`);
console.log(`aspect     ${spec.aspectRatio}   size ${spec.imageSize}`);
if (refParts.length) console.log(`reference  ${references.join(", ")}`);
console.log(`to render  ${queue.length}${skipped.length ? ` (${skipped[0]} already on disk, --force to redo)` : ""}`);
if (dryRun) console.log("MODE       dry run — no API calls, no spend\n");

async function render(p) {
  const res = await fetch(`${ENDPOINT}/${model}:generateContent`, {
    method: "POST",
    headers: { "x-goog-api-key": key, "Content-Type": "application/json" },
    body: JSON.stringify({
      contents: [
        {
          parts: refParts.length
            ? [...refParts, { text: `${STYLE_ANCHOR}\n\n${p.prompt}` }]
            : [{ text: p.prompt }],
        },
      ],
      generationConfig: {
        responseModalities: ["TEXT", "IMAGE"],
        imageConfig: { aspectRatio: spec.aspectRatio, imageSize: spec.imageSize },
      },
    }),
  });

  if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);

  const body = await res.json();
  const parts = body?.candidates?.[0]?.content?.parts ?? [];
  const img = parts.find(x => x.inlineData?.data)?.inlineData;
  if (!img) {
    const why = body?.promptFeedback?.blockReason ?? parts.find(x => x.text)?.text?.slice(0, 200) ?? "no inlineData in response";
    throw new Error(`no image returned — ${why}`);
  }
  writeFileSync(join(root, p.out), Buffer.from(img.data, "base64"));
  return Buffer.from(img.data, "base64").length;
}

const ok = [];
const failed = [];

for (const [i, p] of queue.entries()) {
  const tag = `[${i + 1}/${queue.length}] ${p.slug}`;

  if (dryRun) {
    console.log(`${tag}\n  -> ${p.out}`);
    console.log(`  labels (${p.labels.length}): ${p.labels.join(" | ")}`);
    console.log(`  prompt: ${p.prompt.length} chars\n`);
    continue;
  }

  try {
    const bytes = await render(p);
    console.log(`${tag}  ok  ${(bytes / 1024).toFixed(0)} KB -> ${p.out}`);
    ok.push(p.slug);
  } catch (err) {
    console.error(`${tag}  FAILED  ${err.message}`);
    failed.push({ slug: p.slug, error: err.message });
  }

  if (i < queue.length - 1) await new Promise(r => setTimeout(r, delay));
}

if (dryRun) {
  console.log(`Dry run complete. ${queue.length} prompts ready.`);
  process.exit(0);
}

console.log(`\nrendered ${ok.length}   failed ${failed.length}`);
if (failed.length) {
  for (const f of failed) console.error(`  ${f.slug}: ${f.error}`);
}
console.log("\nNow check every label against illustrations/briefs.json before using any of these.");
process.exit(failed.length ? 1 : 0);
