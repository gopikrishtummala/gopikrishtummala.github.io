/**
 * schema.org JSON-LD builders.
 *
 * Every page gets exactly one JSON-LD block, emitted by Layout.astro. Callers
 * that know what the page *is* pass a schema built here; everything else falls
 * back to `pageSchema`.
 *
 * Why this exists: Layout.astro used to emit `BlogPosting` on every route,
 * which put `datePublished: "undefined"` on the homepage and every listing
 * page. A `BlogPosting` without a date is invalid, so Google discarded it.
 *
 * Facts about the owner come from src/data/career.ts, src/data/tracks.ts and
 * src/data/profiles.ts. Per AGENTS.md, nothing here may claim more than those
 * files and the CV already say.
 */
import { SITE } from "@/config";
import { CAREER } from "@/data/career";
import { SAME_AS } from "@/data/profiles";

const site = SITE.website.replace(/\/+$/, "");

/** Stable @id anchors, so nodes can cross-reference instead of repeating. */
export const ID = {
  person: `${site}/#person`,
  website: `${site}/#website`,
} as const;

/** Current role, derived from the newest career entry so the two never drift. */
const current = CAREER[0];
/** "Latitude AI · Autonomous Driving" -> "Latitude AI" */
const currentEmployer = current.subtitle.split("·")[0].trim();

/** The Person node: the entity this whole site is about. */
export const person = () => ({
  "@type": "Person",
  "@id": ID.person,
  name: SITE.author,
  url: `${site}/`,
  image: `${site}/gokul.jpg`,
  description: SITE.desc,
  jobTitle: current.title,
  worksFor: { "@type": "Organization", name: currentEmployer },
  alumniOf: [
    // Degree-granting institutions in src/data/career.ts.
    { "@type": "CollegeOrUniversity", name: "The Ohio State University" },
    {
      "@type": "CollegeOrUniversity",
      name: "Indian Institute of Technology Madras",
    },
  ],
  knowsAbout: [
    "Machine Learning",
    "Distributed Training",
    "Autonomous Vehicles",
    "Computer Vision",
    "Generative AI",
  ],
  sameAs: SAME_AS,
});

/** The WebSite node, referenced by every page via `isPartOf`. */
export const website = () => ({
  "@type": "WebSite",
  "@id": ID.website,
  url: `${site}/`,
  name: SITE.title,
  description: SITE.desc,
  inLanguage: "en-US",
  publisher: { "@id": ID.person },
});

/**
 * Homepage: a ProfilePage about the Person, plus the Person and WebSite nodes.
 * This is what lets Google treat the author as an entity rather than as a
 * string that happens to appear in a title tag.
 */
export const homeSchema = () => ({
  "@context": "https://schema.org",
  "@graph": [
    person(),
    website(),
    {
      "@type": "ProfilePage",
      "@id": `${site}/#webpage`,
      url: `${site}/`,
      name: SITE.title,
      description: SITE.desc,
      isPartOf: { "@id": ID.website },
      about: { "@id": ID.person },
      primaryImageOfPage: `${site}/gokul.jpg`,
      inLanguage: "en-US",
    },
  ],
});

export interface ArticleSchemaInput {
  /** "BlogPosting" for posts, "TechArticle" for cheatsheets and references. */
  type?: "BlogPosting" | "TechArticle";
  /** The bare title, with no " | site name" suffix. */
  headline: string;
  description?: string;
  canonicalURL: string | URL;
  image?: string | URL;
  pubDatetime?: Date;
  modDatetime?: Date | null;
  /** Post tags, emitted as `keywords`. */
  keywords?: readonly string[];
  /** The post's track name, emitted as `articleSection`. */
  section?: string;
}

/**
 * A post or reference page. Adds the fields Google actually reads and the
 * previous BlogPosting block left out: description, publisher,
 * mainEntityOfPage, keywords and articleSection.
 */
export const articleSchema = ({
  type = "BlogPosting",
  headline,
  description,
  canonicalURL,
  image,
  pubDatetime,
  modDatetime,
  keywords,
  section,
}: ArticleSchemaInput) => {
  const url = canonicalURL.toString();
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": type,
        "@id": `${url}#article`,
        // Google truncates headlines past ~110 characters.
        headline: headline.slice(0, 110),
        ...(description && { description }),
        ...(image && { image: image.toString() }),
        ...(pubDatetime && { datePublished: pubDatetime.toISOString() }),
        // Google treats a missing dateModified as "never updated".
        dateModified: (modDatetime ?? pubDatetime)?.toISOString(),
        author: { "@id": ID.person },
        publisher: { "@id": ID.person },
        mainEntityOfPage: { "@id": url },
        isPartOf: { "@id": ID.website },
        ...(keywords?.length && { keywords: keywords.join(", ") }),
        ...(section && { articleSection: section }),
        inLanguage: "en-US",
      },
      {
        "@type": "WebPage",
        "@id": url,
        url,
        name: headline,
        ...(description && { description }),
        isPartOf: { "@id": ID.website },
        inLanguage: "en-US",
      },
      person(),
      website(),
    ],
  };
};

/**
 * Anything that is not the homepage and not an article: listings, tag pages,
 * the CV, search. A plain WebPage, which is true, instead of a dateless
 * BlogPosting, which was not.
 */
export const pageSchema = ({
  title,
  description,
  canonicalURL,
}: {
  title: string;
  description?: string;
  canonicalURL: string | URL;
}) => {
  const url = canonicalURL.toString();
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "WebPage",
        "@id": url,
        url,
        name: title,
        ...(description && { description }),
        isPartOf: { "@id": ID.website },
        about: { "@id": ID.person },
        inLanguage: "en-US",
      },
      website(),
    ],
  };
};

export interface Crumb {
  name: string;
  /** Absolute path. Omit on the current page: the last crumb carries no URL. */
  href?: string;
}

/**
 * A BreadcrumbList for a visible breadcrumb trail. Google only shows the trail
 * in search results when this markup is present and its names match what the
 * page displays, so callers pass the same crumbs they render.
 */
export const breadcrumbSchema = (crumbs: Crumb[], origin: string | URL) => ({
  "@context": "https://schema.org",
  "@type": "BreadcrumbList",
  itemListElement: crumbs.map((crumb, index) => ({
    "@type": "ListItem",
    position: index + 1,
    name: crumb.name,
    ...(crumb.href && { item: new URL(crumb.href, origin).href }),
  })),
});
