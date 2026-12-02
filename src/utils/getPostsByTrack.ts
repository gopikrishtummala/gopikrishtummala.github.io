import type { CollectionEntry } from "astro:content";
import getSortedPosts from "./getSortedPosts";
import postFilter from "./postFilter";
import { SERIES, getSeriesById, type SeriesDef } from "@/data/series";
import type { TrackName } from "@/data/tracks";

export type Track = TrackName;

type Post = CollectionEntry<"blog">;

export interface SeriesGroup {
  series: SeriesDef;
  /** Hub post (series_order 0), if the series has one. */
  hub?: Post;
  /** Numbered parts, sorted by series_order (1..N). */
  parts: Post[];
}

/** All posts of one series, sorted: hub first (order 0), then 1..N. */
export function getSeriesPosts(posts: Post[], seriesId: string): Post[] {
  return posts
    .filter(p => p.data.series_id === seriesId && postFilter(p))
    .sort((a, b) => (a.data.series_order ?? 0) - (b.data.series_order ?? 0));
}

/**
 * Series position of a post: the series, its ordered posts, and where this
 * post sits. Undefined for standalone posts.
 */
export function getSeriesContext(posts: Post[], post: Post) {
  const series = getSeriesById(post.data.series_id);
  if (!series) return undefined;
  const all = getSeriesPosts(posts, series.id);
  const parts = all.filter(p => (p.data.series_order ?? 0) > 0);
  const hub = all.find(p => p.data.series_order === 0);
  const index = all.findIndex(p => p.id === post.id);
  return {
    series,
    hub,
    parts,
    order: post.data.series_order ?? 0,
    total: parts.length,
    prev: index > 0 ? all[index - 1] : undefined,
    next: index >= 0 && index < all.length - 1 ? all[index + 1] : undefined,
  };
}

/** Series in a track, in the order they are declared in src/data/series.ts. */
export function getSeriesGroups(posts: Post[], track: Track): SeriesGroup[] {
  return SERIES.filter(s => s.track === track)
    .map(series => {
      const all = getSeriesPosts(posts, series.id);
      return {
        series,
        hub: all.find(p => p.data.series_order === 0),
        parts: all.filter(p => (p.data.series_order ?? 0) > 0),
      };
    })
    .filter(g => g.hub || g.parts.length > 0);
}

/**
 * Posts in a track: each series in order (hub, then parts 1..N), then the
 * standalone posts, newest first.
 */
export const getPostsByTrack = (posts: Post[], track: Track): Post[] => {
  const inTrack = posts.filter(p => p.data.track === track);
  const seriesPosts = getSeriesGroups(inTrack, track).flatMap(g => [
    ...(g.hub ? [g.hub] : []),
    ...g.parts,
  ]);
  const standalone = getSortedPosts(inTrack.filter(p => !p.data.series_id));
  return [...seriesPosts, ...standalone];
};

export default getPostsByTrack;
