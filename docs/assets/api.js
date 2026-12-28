/* moongl API reference — filter generated entries by name or signature. */
(() => {
  "use strict";
  const input = document.getElementById("api-filter");
  const count = document.getElementById("api-count");
  const empty = document.getElementById("api-empty");
  if (!input || !count) return;
  const items = Array.from(document.querySelectorAll(".api-item"));
  const pkgs = Array.from(document.querySelectorAll(".api-pkg"));

  function update() {
    const query = input.value.trim().toLowerCase();
    let visible = 0;
    items.forEach((item) => {
      const hay = (item.dataset.name + " " + item.textContent).toLowerCase();
      const hit = query === "" || hay.includes(query);
      item.classList.toggle("hidden", !hit);
      if (hit) visible += 1;
    });
    pkgs.forEach((pkg) => {
      const any = Array.from(pkg.querySelectorAll(".api-item")).some(
        (item) => !item.classList.contains("hidden"));
      pkg.classList.toggle("hidden", !any);
    });
    count.textContent = `${visible} of ${items.length} entries`;
    if (empty) empty.classList.toggle("on", visible === 0);
  }

  input.addEventListener("input", update);
  update();
})();
