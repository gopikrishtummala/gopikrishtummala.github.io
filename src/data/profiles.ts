/**
 * Canonical off-site profile URLs for the site owner.
 *
 * Single source of truth: `SOCIALS` in src/constants.ts builds its links from
 * here, and `src/utils/structuredData.ts` emits them as schema.org `sameAs` so
 * Google can tie this domain to the same person across the web.
 *
 * Only add a URL that is verified to belong to the owner. A wrong `sameAs`
 * weakens entity resolution instead of helping it.
 */
export const PROFILES = {
  github: "https://github.com/gopikrishtummala",
  linkedin: "https://www.linkedin.com/in/gopi-krishna-tummala-00294415/",
  email: "mailto:tummalag.cseosu@gmail.com",
  x: "https://x.com/iamgopikrishna",
  // Add when the URL is confirmed, then it flows into `sameAs` automatically:
  // scholar: "https://scholar.google.com/citations?user=...",
  // orcid: "https://orcid.org/...",
} as const;

/** The X handle, for the twitter:* meta tags. Derived so it cannot drift. */
export const X_HANDLE = `@${PROFILES.x.split("/").pop()}`;

/** Profile URLs for schema.org `sameAs`: real profile pages only, no mailto. */
export const SAME_AS: string[] = Object.entries(PROFILES)
  .filter(([key]) => key !== "email")
  .map(([, url]) => url);
