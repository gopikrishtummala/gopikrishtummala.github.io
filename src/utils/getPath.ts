import { BLOG_PATH } from "@/content.config";
import { slugifyStr } from "./slugify";
import type { CollectionEntry } from "astro:content";

/**
 * Get full path of a blog post
 * @param id - id of the blog post (aka slug)
 * @param filePath - the blog post full file location
 * @param includeBase - whether to include `/posts` in return value
 * @returns blog post path
 */
export function getPath(
  id: string,
  filePath: string | undefined,
  includeBase = true
) {
  const pathSegments = filePath
    ?.replace(BLOG_PATH, "")
    .split("/")
    .filter(path => path !== "") // remove empty string in the segments ["", "other-path"] <- empty string will be removed
    .filter(path => !path.startsWith("_")) // exclude directories start with underscore "_"
    .slice(0, -1) // remove the last segment_ file name_ since it's unnecessary
    .map(segment => slugifyStr(segment)); // slugify each segment path

  const basePath = includeBase ? "/posts" : "";

  // Making sure `id` does not contain the directory
  const blogId = id.split("/");
  const slug = blogId.length > 0 ? blogId.slice(-1) : blogId;

  // If not inside the sub-dir, simply return the file path
  if (!pathSegments || pathSegments.length < 1) {
    return [basePath, slug].join("/");
  }

  return [basePath, ...pathSegments, slug].join("/");
}

/**
 * Get the URL path for a blog post. The URL is derived from the file location:
 * src/data/blog/<folder>/<file>.md -> /posts/<folder>/<file>
 * @param post - the blog post entry
 * @param includeBase - whether to include `/posts` in return value
 * @returns blog post URL path
 */
export function getPostPath(
  post: CollectionEntry<"blog"> | null | undefined,
  includeBase = true
) {
  if (!post) {
    throw new Error("Invalid post entry: post is null or undefined");
  }
  return getPath(post.id, post.filePath, includeBase);
}
