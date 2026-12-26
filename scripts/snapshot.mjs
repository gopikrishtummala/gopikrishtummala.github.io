/**
 * Build-output snapshot for the Astro upgrade.
 *
 * The repo has no test suite, so this is the safety net: it records the route
 * list and a set of per-route content invariants that survive whitespace and
 * CSS-class churn. Diff a snapshot taken before an upgrade against one taken
 * after; anything that moves is either explained or a regression.
 *
 *   node scripts/snapshot.mjs dist > before.csv
 *   # ...upgrade...
 *   node scripts/snapshot.mjs dist > after.csv
 *   diff before.csv after.csv
 *
 * Columns are deliberately coarse counts. If Astro 7's default markdown
 * processor silently stops running rehype-katex, katex_spans drops to zero
 * across every maths route in one line of diff output.
 */
import { readFile, readdir } from "node:fs/promises";
import { join, relative, sep } from "node:path";

const root = process.argv[2] ?? "dist";

const COLUMNS = [
  "route",
  "katex_spans",
  "mermaid_blocks",
  "shiki_blocks",
  "shiki_diff_marks",
  "shiki_filename_marks",
  "h2_ids",
  "h3_ids",
  "internal_post_links",
  "body_words",
];

const count = (html, re) => (html.match(re) ?? []).length;

async function* walk(dir) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* walk(path);
    else if (entry.name.endsWith(".html")) yield path;
  }
}

function measure(html) {
  // Strip script/style before counting words so bundled JS never inflates it.
  const text = html
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<[^>]+>/g, " ");

  return {
    katex_spans: count(html, /class="katex/g),
    mermaid_blocks: count(html, /data-language="mermaid"/g),
    shiki_blocks: count(html, /class="astro-code/g),
    shiki_diff_marks: count(html, /\bdiff\s+(?:add|remove)\b/g),
    shiki_filename_marks: count(html, /--file-name-offset/g),
    h2_ids: count(html, /<h2[^>]*\sid="/g),
    h3_ids: count(html, /<h3[^>]*\sid="/g),
    internal_post_links: count(html, /href="\/posts\//g),
    body_words: text.split(/\s+/).filter(Boolean).length,
  };
}

const rows = [];
for await (const file of walk(root)) {
  const route =
    "/" + relative(root, file).split(sep).join("/").replace(/index\.html$/, "");
  const m = measure(await readFile(file, "utf8"));
  rows.push([route, ...COLUMNS.slice(1).map(c => m[c])].join(","));
}

rows.sort();
console.log(COLUMNS.join(","));
console.log(rows.join("\n"));
