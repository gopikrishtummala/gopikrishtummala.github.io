import { defineCollection } from "astro:content";
import { z } from "astro/zod";
import { glob } from "astro/loaders";
import { SITE } from "@/config";
import { TRACK_NAMES } from "@/data/tracks";
import { SERIES_IDS } from "@/data/series";

export const BLOG_PATH = "src/data/blog";

const blog = defineCollection({
  loader: glob({ pattern: "**/[^_]*.{md,mdx}", base: `./${BLOG_PATH}` }),
  schema: ({ image }) =>
    z.object({
      author: z.string().default(SITE.author),
      pubDatetime: z.date(),
      modDatetime: z.date().optional().nullable(),
      title: z.string(),
      featured: z.boolean().optional(),
      draft: z.boolean().optional(),
      tags: z.array(z.string()).default(["others"]),
      ogImage: image().or(z.string()).optional(),
      description: z.string(),
      canonicalURL: z.string().optional(),
      hideEditPost: z.boolean().optional(),
      timezone: z.string().optional(),
      // New fields for Knowledge Hub
      // Track names come from src/data/tracks.ts; series from src/data/series.ts.
      track: z.enum(TRACK_NAMES).optional(),
      series_id: z.enum(SERIES_IDS).optional(),
      // 1..N within the series; 0 marks the series hub (map or overview).
      series_order: z.number().int().min(0).optional(),
      // deep-dive: default. interview: interview preparation.
      // personal: outside the tracks (reading lists, publications).
      type: z.enum(["deep-dive", "engineering-note", "interview", "personal"]).default("deep-dive"),
      difficulty: z.enum(['Beginner', 'Intermediate', 'Advanced']).optional(),
      interview_relevance: z.array(z.enum(['Theory', 'System Design', 'Coding', 'Behavioral', 'ML-Infra'])).optional(),
      related_paper: z.string().optional(),
      // Hero illustration generated from illustrations/briefs.json.
      // Raster, so it is a self-contained dark panel in both themes.
      // See docs/writing/generated-illustrations.md.
      illustration: image().optional(),
      illustration_alt: z.string().optional(),
      illustration_caption: z.string().optional(),
      estimated_read_time: z.number().optional(),
    }),
});

export const collections = { blog };
