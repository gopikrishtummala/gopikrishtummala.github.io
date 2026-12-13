/**
 * Header navigation. "Learn" is built from src/data/tracks.ts and
 * src/data/series.ts, so a new track or series appears here automatically.
 *
 * Tags and Archives are not in the header; /posts links to both.
 */
export const NAV_LINKS = [
  { href: "/posts", label: "Posts" },
  { href: "/conferences", label: "Conferences" },
  { href: "/cheatsheets", label: "Cheatsheets" },
  { href: "/resources", label: "Resources" },
  { href: "/about", label: "About" },
  { href: "/cv", label: "CV" },
] as const;
