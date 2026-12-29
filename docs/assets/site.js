/* moongl theme switch and quiet interaction guards.
 *
 * Two themes only: light and dark. The first load of a tab follows
 * prefers-color-scheme; an explicit toggle is remembered for the rest of the
 * session in sessionStorage ("moongl.theme"), so refreshing returns to the
 * system preference. Nothing here reads the clock or switches by schedule.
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
      const value = sessionStorage.getItem(KEY);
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
        sessionStorage.setItem(KEY, next);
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

  /* The page scrollbar stays out of sight while the page rests at the top. */
  const topState = () => {
    const y = window.scrollY || window.pageYOffset || 0;
    root.classList.toggle("at-top", y <= 0);
  };
  addEventListener("scroll", topState, { passive: true });
  topState();

  /* Quiet page: no ghost drags, no whole-page Ctrl+A / Cmd+A. */
  document.addEventListener("dragstart", (event) => {
    const target = event.target;
    if (target && target.closest && target.closest("input, textarea")) return;
    event.preventDefault();
  });

  document.addEventListener("keydown", (event) => {
    if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
    if ((event.key || "").toLowerCase() !== "a") return;
    const target = event.target;
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
    const block = target && target.closest ? target.closest("pre") : null;
    if (block) {
      const range = document.createRange();
      range.selectNodeContents(block);
      const selection = window.getSelection();
      if (selection) {
        selection.removeAllRanges();
        selection.addRange(range);
      }
    }
    event.preventDefault();
  });

  document.querySelectorAll("[data-copy]").forEach((button) => {
    const label = button.textContent;
    let resetTimer = null;
    button.addEventListener("click", () => {
      const value = button.dataset.copy || "";
      const done = () => {
        button.textContent = "Copied";
        button.classList.add("copied");
        if (resetTimer) clearTimeout(resetTimer);
        resetTimer = setTimeout(() => {
          button.textContent = label;
          button.classList.remove("copied");
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(value).then(done, () => {});
      } else {
        const ta = document.createElement("textarea");
        ta.value = value;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try {
          document.execCommand("copy");
          done();
        } catch (error) {}
        ta.remove();
      }
    });
  });
})();
