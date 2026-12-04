/**
 * Post page enhancements, run on every post page load:
 *
 *   - a reading-progress bar along the top edge
 *   - "#" links on article headings, for sharing a section
 *   - Copy buttons on code blocks (not on Mermaid source, which becomes a
 *     diagram)
 *
 * Each step marks what it has done, so running twice (view transitions)
 * never duplicates anything.
 */

let onScroll: (() => void) | undefined;

function progressBar() {
  let bar = document.querySelector<HTMLElement>("#reading-progress");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "reading-progress";
    bar.className = "progress-bar";
    bar.setAttribute("aria-hidden", "true");
    document.body.appendChild(bar);
  }
  if (onScroll) document.removeEventListener("scroll", onScroll);
  onScroll = () => {
    const el = document.documentElement;
    const max = el.scrollHeight - el.clientHeight;
    bar!.style.width = `${max > 0 ? (el.scrollTop / max) * 100 : 0}%`;
  };
  document.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

function headingLinks(article: HTMLElement) {
  article.querySelectorAll<HTMLElement>("h2[id], h3[id], h4[id]").forEach(h => {
    if (h.querySelector(".heading-link")) return;
    h.classList.add("group");
    const a = document.createElement("a");
    a.className =
      "heading-link ms-2 no-underline opacity-75 md:opacity-0 md:group-hover:opacity-100 md:focus:opacity-100";
    a.href = `#${h.id}`;
    a.setAttribute("aria-label", `Link to section: ${h.textContent?.trim() ?? ""}`);
    a.innerHTML = '<span aria-hidden="true">#</span>';
    h.appendChild(a);
  });
}

function copyButtons(article: HTMLElement) {
  article.querySelectorAll<HTMLPreElement>("pre:not([data-language='mermaid'])").forEach(pre => {
    if (pre.dataset.copy) return;
    pre.dataset.copy = "1";
    pre.tabIndex = 0;

    const wrapper = document.createElement("div");
    wrapper.style.position = "relative";
    pre.parentNode?.insertBefore(wrapper, pre);
    wrapper.appendChild(pre);

    const button = document.createElement("button");
    button.type = "button";
    button.className =
      "copy-code absolute end-3 -top-3 rounded border border-border bg-muted px-2 py-1 text-xs leading-4 font-medium text-foreground";
    button.textContent = "Copy";
    // On the wrapper, not inside <pre>, so it is never part of the copied text.
    wrapper.appendChild(button);

    button.addEventListener("click", async () => {
      const text = pre.querySelector("code")?.innerText ?? "";
      try {
        await navigator.clipboard.writeText(text);
        button.textContent = "Copied";
      } catch {
        button.textContent = "Press Ctrl+C";
      }
      setTimeout(() => (button.textContent = "Copy"), 900);
    });
  });
}

document.addEventListener("astro:page-load", () => {
  const article = document.querySelector<HTMLElement>("#article");
  if (!article) {
    document.querySelector("#reading-progress")?.remove();
    if (onScroll) document.removeEventListener("scroll", onScroll);
    return;
  }
  progressBar();
  headingLinks(article);
  copyButtons(article);
});
