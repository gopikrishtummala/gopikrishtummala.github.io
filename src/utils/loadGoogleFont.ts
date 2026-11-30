import { readFile } from "node:fs/promises";
import { join } from "node:path";

/**
 * Fonts for OG image generation (satori).
 *
 * These are read from disk, not fetched from Google at build time: a network
 * blip or a change to Google's stylesheet format used to fail the whole build.
 * Run `node scripts/vendor-fonts.mjs` to refresh the vendored files.
 */
const FONTS = [
  { name: "IBM Plex Mono", file: "ibm-plex-mono-400.ttf", weight: 400, style: "normal" },
  { name: "IBM Plex Mono", file: "ibm-plex-mono-700.ttf", weight: 700, style: "bold" },
] as const;

type LoadedFont = {
  name: string;
  data: ArrayBuffer;
  weight: number;
  style: string;
};

let cache: LoadedFont[] | null = null;

/**
 * The `text` parameter is kept for call-site compatibility. Google's API
 * subsets by text; local files are already small enough that subsetting
 * per-image would cost more than it saves.
 */
async function loadFonts(_text?: string): Promise<LoadedFont[]> {
  if (cache) return cache;

  cache = await Promise.all(
    FONTS.map(async ({ name, file, weight, style }) => {
      // Resolved from the project root, not import.meta.url: this module is
      // bundled into dist/chunks at build time, so a module-relative path
      // would point at a directory that does not exist.
      const buffer = await readFile(join(process.cwd(), "src/assets/fonts", file));
      const data = buffer.buffer.slice(
        buffer.byteOffset,
        buffer.byteOffset + buffer.byteLength
      ) as ArrayBuffer;
      return { name, data, weight, style };
    })
  );

  return cache;
}

export default loadFonts;
