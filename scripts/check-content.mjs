#!/usr/bin/env node
/**
 * Content checks that run before `astro build`.
 *
 * The Zod schema in src/content.config.ts already checks each post on its
 * own (valid track name, valid series id, types). This script checks what a
 * per-file schema cannot see: how posts relate to each other.
 *
 *   - Every non-draft post has a track, unless it is `type: personal`.
 *   - A series' parts are numbered 1..N with no gaps or duplicates, and it
 *     has at most one hub (series_order 0).
 *   - `series_id` and `series_order` appear together.
 *   - A post's track matches the track its series belongs to.
 *   - Every track has at least one post, so no /learn page is empty.
 *   - No two posts resolve to the same URL.
 *   - Every cheatsheet page is listed in src/data/cheatsheets.ts with a valid
 *     track (or null), and every listed sheet has a page.
 *
 * Exit code 1 on any error, so the build stops.
 * Needs Node >= 22.18 (it imports the .ts data files with type stripping).
 */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { parse } from "yaml";
import { TRACKS } from "../src/data/tracks.ts";
import { SERIES } from "../src/data/series.ts";
import { CHEATSHEETS } from "../src/data/cheatsheets.ts";

const ROOT = new URL("..", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const BLOG = join(ROOT, "src", "data", "blog");

const errors = [];
const fail = (file, msg) => errors.push(`${file}: ${msg}`);

function walk(dir) {
  return readdirSync(dir).flatMap(name => {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) return walk(full);
    return /\.(md|mdx)$/.test(name) && !name.startsWith("_") ? [full] : [];
  });
}

function frontmatter(file) {
  const text = readFileSync(file, "utf8");
  const m = text.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  if (!m) return null;
  try {
    return parse(m[1]) ?? {};
  } catch (e) {
    fail(file, `frontmatter is not valid YAML: ${e.message}`);
    return null;
  }
}

/** Mirror of getPath(): folders kept, underscored folders dropped, slugified. */
function routeOf(rel) {
  const parts = rel.replace(/\.(md|mdx)$/, "").split(sep);
  const kept = parts.filter(p => !p.startsWith("_")).map(p =>
    p.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")
  );
  return "/posts/" + kept.join("/");
}

const posts = [];
for (const file of walk(BLOG)) {
  const rel = relative(BLOG, file);
  // Folders starting with _ (e.g. _releases) are not part of the blog.
  if (rel.split(sep).some(p => p.startsWith("_"))) continue;
  const data = frontmatter(file);
  if (!data) continue;
  if (data.draft) continue;
  posts.push({ rel, data });
}

const trackNames = new Set(TRACKS.map(t => t.name));

// Track presence.
for (const { rel, data } of posts) {
  if (!data.track && data.type !== "personal") {
    fail(rel, "has no `track:` (add one, or set `type: personal`)");
  }
  if (data.track && !trackNames.has(data.track)) {
    fail(rel, `unknown track "${data.track}"`);
  }
  const hasId = data.series_id !== undefined;
  const hasOrder = data.series_order !== undefined;
  if (hasId !== hasOrder) {
    fail(rel, "`series_id` and `series_order` must be set together");
  }
}

// Series order and track consistency.
for (const series of SERIES) {
  const members = posts.filter(p => p.data.series_id === series.id);
  if (members.length === 0) {
    errors.push(`series "${series.id}": has no posts`);
    continue;
  }
  for (const { rel, data } of members) {
    if (data.track !== series.track) {
      fail(rel, `track "${data.track}" does not match series "${series.id}" track "${series.track}"`);
    }
  }
  const byOrder = new Map();
  for (const m of members) {
    const o = m.data.series_order;
    if (!Number.isInteger(o) || o < 0) {
      fail(m.rel, `series_order must be a whole number >= 0, got ${o}`);
      continue;
    }
    if (byOrder.has(o)) {
      fail(m.rel, `series "${series.id}" already has order ${o} (${byOrder.get(o)})`);
    }
    byOrder.set(o, m.rel);
  }
  const parts = [...byOrder.keys()].filter(o => o > 0).sort((a, b) => a - b);
  parts.forEach((o, i) => {
    if (o !== i + 1) {
      errors.push(
        `series "${series.id}": parts must run 1..N without gaps; found ${parts.join(", ")}`
      );
    }
  });
}
const knownSeries = new Set(SERIES.map(s => s.id));
for (const { rel, data } of posts) {
  if (data.series_id && !knownSeries.has(data.series_id)) {
    fail(rel, `unknown series_id "${data.series_id}" (add it to src/data/series.ts)`);
  }
}

// Every track has an entry point.
for (const t of TRACKS) {
  if (!posts.some(p => p.data.track === t.name)) {
    errors.push(`track "${t.name}": has no posts, so /learn/${t.id} would be empty`);
  }
}

// Unique routes.
const routes = new Map();
for (const { rel } of posts) {
  const r = routeOf(rel);
  if (routes.has(r)) fail(rel, `same URL ${r} as ${routes.get(r)}`);
  routes.set(r, rel);
}

// Cheatsheets.
const SHEET_DIR = join(ROOT, "src", "pages", "cheatsheets");
const sheetFiles = new Set(
  readdirSync(SHEET_DIR).filter(f => f.endsWith(".md")).map(f => f.replace(/\.md$/, ""))
);
const trackIds = new Set(TRACKS.map(t => t.id));
const listed = new Set();
for (const c of CHEATSHEETS) {
  if (listed.has(c.id)) errors.push(`cheatsheet "${c.id}": listed twice in src/data/cheatsheets.ts`);
  listed.add(c.id);
  if (!sheetFiles.has(c.id)) errors.push(`cheatsheet "${c.id}": listed but src/pages/cheatsheets/${c.id}.md does not exist`);
  if (c.track !== null && !trackIds.has(c.track)) errors.push(`cheatsheet "${c.id}": unknown track "${c.track}"`);
}
for (const f of sheetFiles) {
  if (!listed.has(f)) errors.push(`cheatsheet "${f}": page exists but is not listed in src/data/cheatsheets.ts`);
}

const unique = [...new Set(errors)];
if (unique.length) {
  console.error(`check-content: ${unique.length} problem(s)\n`);
  unique.forEach(e => console.error("  " + e));
  process.exit(1);
}
console.log(
  `check-content: ${posts.length} posts, ${SERIES.length} series, ${TRACKS.length} tracks, ${CHEATSHEETS.length} cheatsheets OK`
);
