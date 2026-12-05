/**
 * /llms.txt — the site in one plain-text file, for AI answer engines.
 *
 * Google AI Overviews, ChatGPT, Perplexity and Claude increasingly answer the
 * machine-learning questions this site is written for, and they cite sources
 * they can read cheaply. This gives them the whole map — tracks, series, posts
 * and cheatsheets, each with its description — without crawling 273 routes.
 *
 * Format: https://llmstxt.org/ — H1, a blockquote summary, then `##` sections
 * of `- [title](url): description` links.
 *
 * Everything here is generated from the content collection and the registries
 * in src/data, so it cannot drift from the site.
 */
import type { APIRoute } from "astro";
import { getCollection } from "astro:content";
import { SITE } from "@/config";
import { TRACKS } from "@/data/tracks";
import { SERIES } from "@/data/series";
import { CHEATSHEET_GROUPS } from "@/data/cheatsheets";
import { getPostPath } from "@/utils/getPath";
import getSortedPosts from "@/utils/getSortedPosts";

/** Collapse whitespace so every entry stays on one line. */
const oneLine = (text: string) => text.replace(/\s+/g, " ").trim();

export const GET: APIRoute = async ({ site }) => {
  const base = (site?.href ?? SITE.website).replace(/\/+$/, "");
  const url = (path: string) => `${base}${path.startsWith("/") ? path : `/${path}`}`;
  const link = (title: string, path: string, description?: string) =>
    `- [${oneLine(title)}](${url(path)})${description ? `: ${oneLine(description)}` : ""}`;

  const posts = getSortedPosts(await getCollection("blog"));

  const lines: string[] = [
    `# ${SITE.title}`,
    "",
    `> ${oneLine(SITE.desc)}. A personal engineering knowledge base: ${posts.length} long-form posts, ${CHEATSHEET_GROUPS.reduce((n, g) => n + g.sheets.length, 0)} cheatsheets and ${TRACKS.length} learning tracks on machine learning, generative AI, MLOps, computer vision, autonomous driving and agentic AI.`,
    "",
    "Written by a practising ML engineer; every post is first-hand rather than aggregated. Posts carry a track (subject area) and may belong to an ordered series.",
    "",
    "## Start here",
    "",
    link("Home", "/", "Who the author is and what the site covers"),
    link("About", "/about", "Background and career in machine learning"),
    link("CV", "/cv", "Full professional history and publications"),
    link("Learning tracks", "/learn", "The six subject areas, each an ordered reading path"),
    link("Cheatsheets", "/cheatsheets", "Two-minute refreshers on individual concepts"),
    link("Resources", "/resources", "Verified primary sources: papers, books and courses"),
    "",
    "## Learning tracks",
    "",
    ...TRACKS.map(track => link(track.title, `/learn/${track.id}`, track.description)),
    "",
    "## Series",
    "",
    ...SERIES.map(series =>
      `- ${oneLine(series.title)} (${oneLine(series.track)} track): ${oneLine(series.description)}`
    ),
    "",
  ];

  // Posts, grouped by track so the subject structure survives the flattening.
  for (const track of TRACKS) {
    const tracked = posts.filter(post => post.data.track === track.name);
    if (!tracked.length) continue;
    lines.push(`## Posts: ${track.title}`, "");
    lines.push(
      ...tracked.map(post => link(post.data.title, getPostPath(post), post.data.description))
    );
    lines.push("");
  }

  const untracked = posts.filter(post => !post.data.track);
  if (untracked.length) {
    lines.push("## Posts: other", "");
    lines.push(
      ...untracked.map(post => link(post.data.title, getPostPath(post), post.data.description))
    );
    lines.push("");
  }

  for (const group of CHEATSHEET_GROUPS) {
    lines.push(`## Cheatsheets: ${group.name}`, "");
    lines.push(
      ...group.sheets.map(sheet =>
        link(sheet.title, `/cheatsheets/${sheet.id}`, sheet.description)
      )
    );
    lines.push("");
  }

  return new Response(lines.join("\n"), {
    headers: { "Content-Type": "text/plain; charset=utf-8" },
  });
};
