/* moongl theme switch.
 *
 * Exactly two states: light and dark. The first visit follows
 * prefers-color-scheme; an explicit toggle stores the choice under the
 * localStorage key "moongl.theme". Nothing here reads the clock.
 */
(() => {
  "use strict";
  const KEY = "moongl.theme";
  const root = document.documentElement;
  const media = window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
  const buttons = document.querySelectorAll("[data-theme-toggle]");

  function saved() {
    try {
      const value = localStorage.getItem(KEY);
      return value === "light" || value === "dark" ? value : null;
    } catch (error) {
      return null;
    }
  }

  function apply(theme) {
    root.dataset.theme = theme;
    buttons.forEach((button) => {
      const target = theme === "dark" ? "light" : "dark";
      button.textContent = target === "dark" ? "Dark" : "Light";
      button.setAttribute("aria-label", "Switch to " + target + " theme");
    });
  }

  apply(saved() || root.dataset.theme || "light");

  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      try {
        localStorage.setItem(KEY, next);
      } catch (error) {
      }
      apply(next);
    });
  });

  if (media) {
    const follow = (event) => {
      if (!saved()) apply(event.matches ? "dark" : "light");
    };
    if (media.addEventListener) media.addEventListener("change", follow);
  }
})();
