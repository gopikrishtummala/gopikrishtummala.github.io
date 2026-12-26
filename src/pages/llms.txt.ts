import type { APIRoute } from "astro";
import { SITE } from "@/config";

export const GET: APIRoute = async ({ site }) => {
  const base = (site?.href ?? SITE.website).replace(/\/+$/, "");
  const lines = [
    `# ${SITE.title}`,
    "",
    `> Personal website, CV, and open-source tools of Gopi Krishna Tummala (Staff ML Engineer, Ph.D. Computer Science).`,
    "",
    "## Pages",
    `- [Home](${base}/): Profile, open-source tools, and career timeline`,
    `- [About](${base}/about): Background, experience, publications, and patents`,
    `- [CV](${base}/cv): Curriculum Vitae and downloadable PDF resume`,
    `- [Resources](${base}/resources): Open-source tools (Podium & Inward) and primary engineering resources`,
    `- [Podium](${base}/resources/podium): Browser speaking coach (MIT open source; hosted preview invite-only)`,
    `- [Inward](${base}/resources/inward): Local-first personal pattern-discovery app`,
  ];
  return new Response(lines.join("\n") + "\n", {
    headers: { "Content-Type": "text/plain; charset=utf-8" },
  });
};
