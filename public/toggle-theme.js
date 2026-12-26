/*
 * Two themes: dark (default) and light.
 *
 * The reader's choice is stored in localStorage and always wins. With no
 * stored choice the site is dark; the OS colour scheme does not override it,
 * and changes to the OS setting do not flip a page the reader is on.
 *
 * Runs inline in <head> so data-theme is set before first paint.
 */
const THEMES = ["dark", "light"];
const DEFAULT_THEME = "dark";

function readStoredTheme() {
  try {
    const stored = localStorage.getItem("theme");
    // Older versions offered "cyber" (dark) and "academic" (light).
    if (stored === "cyber") return "dark";
    if (stored === "academic") return "light";
    return THEMES.includes(stored) ? stored : null;
  } catch {
    return null;
  }
}

let themeValue = readStoredTheme() ?? DEFAULT_THEME;

function setPreference() {
  try {
    localStorage.setItem("theme", themeValue);
  } catch {
    /* private mode: the choice lasts for this page only */
  }
  reflectPreference();
}

function reflectPreference() {
  document.firstElementChild.setAttribute("data-theme", themeValue);

  const themeBtn = document.querySelector("#theme-btn");
  if (themeBtn) {
    const next = themeValue === "dark" ? "light" : "dark";
    themeBtn.setAttribute("aria-label", `Switch to ${next} theme`);
    themeBtn.setAttribute("title", `Switch to ${next} theme`);
  }

  const body = document.body;
  if (body) {
    const bgColor = window.getComputedStyle(body).backgroundColor;
    document
      .querySelector("meta[name='theme-color']")
      ?.setAttribute("content", bgColor);
  }
}

// Set early so the page never paints in the wrong theme.
reflectPreference();

window.onload = () => {
  function setThemeFeature() {
    reflectPreference();
    document.querySelector("#theme-btn")?.addEventListener("click", () => {
      themeValue = themeValue === "dark" ? "light" : "dark";
      setPreference();
    });
  }

  setThemeFeature();
  document.addEventListener("astro:after-swap", setThemeFeature);
};

// Keep theme-color stable across view transitions (Android address bar).
document.addEventListener("astro:before-swap", event => {
  const bgColor = document
    .querySelector("meta[name='theme-color']")
    ?.getAttribute("content");
  event.newDocument
    .querySelector("meta[name='theme-color']")
    ?.setAttribute("content", bgColor);
});
