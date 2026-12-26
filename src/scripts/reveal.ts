/**
 * Fade-in on scroll for elements with the `.reveal` class.
 *
 * Content is visible by default. Only once this script runs does it mark
 * <html> with `reveal-ready`, which is what lets CSS hide not-yet-seen
 * elements. So if the script never runs, nothing is ever stuck invisible.
 */
function initReveal() {
  const root = document.documentElement;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  if (!("IntersectionObserver" in window)) return;

  const observer = new IntersectionObserver(
    entries => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          observer.unobserve(entry.target);
        }
      }
    },
    { threshold: 0.05, rootMargin: "0px 0px -5% 0px" }
  );

  document.querySelectorAll(".reveal:not(.visible)").forEach(el => observer.observe(el));
  root.classList.add("reveal-ready");
}

document.addEventListener("astro:page-load", initReveal);
