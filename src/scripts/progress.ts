/**
 * Reading progress, kept only in this browser (localStorage).
 *
 * A post counts as read once the reader scrolls past most of it. Track pages
 * and homepage track cards show what has been read, and track pages offer a
 * reset. Nothing leaves the browser; if storage is blocked, progress is
 * simply not shown.
 */
const KEY = "read-posts";

/** Normalise "/posts/a/b/" and "/posts/a/b" to the same key. */
const norm = (path: string) => path.replace(/\/+$/, "");

export function getRead(): Set<string> {
  try {
    const raw = localStorage.getItem(KEY);
    return new Set(raw ? (JSON.parse(raw) as string[]).map(norm) : []);
  } catch {
    return new Set();
  }
}

function save(read: Set<string>) {
  try {
    localStorage.setItem(KEY, JSON.stringify([...read]));
  } catch {
    /* storage blocked: progress is not kept */
  }
}

export function markRead(path: string) {
  const read = getRead();
  if (read.has(norm(path))) return;
  read.add(norm(path));
  save(read);
}

export function clearRead(paths: string[]) {
  const read = getRead();
  paths.forEach(p => read.delete(norm(p)));
  save(read);
}

export const isRead = (read: Set<string>, path: string) => read.has(norm(path));

/**
 * On a post page: mark it read when the reader reaches 70% of the article.
 * Returns a cleanup function.
 */
export function watchArticle(article: HTMLElement, path: string) {
  const onScroll = () => {
    const rect = article.getBoundingClientRect();
    const seen = (window.innerHeight - rect.top) / rect.height;
    if (seen >= 0.7) {
      markRead(path);
      window.removeEventListener("scroll", onScroll);
    }
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  return () => window.removeEventListener("scroll", onScroll);
}
