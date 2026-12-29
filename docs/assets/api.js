/* moongl API reference — filter by horizontal package pill or text query. */
(() => {
  "use strict";
  const input = document.getElementById("api-filter");
  const count = document.getElementById("api-count");
  const empty = document.getElementById("api-empty");
  const pills = Array.from(document.querySelectorAll(".api-pill"));
  if (!input || !count) return;
  const items = Array.from(document.querySelectorAll(".api-item"));
  const pkgs = Array.from(document.querySelectorAll(".api-pkg"));
  let activePkg = "";

  function update() {
    const query = input.value.trim().toLowerCase();
    let visible = 0;
    pkgs.forEach((pkg) => {
      const pkgMatch = activePkg === "" || pkg.id === activePkg;
      let pkgVisible = 0;
      Array.from(pkg.querySelectorAll(".api-item")).forEach((item) => {
        const hay = (item.dataset.name + " " + item.textContent).toLowerCase();
        const hit = pkgMatch && (query === "" || hay.includes(query));
        item.classList.toggle("hidden", !hit);
        if (hit) {
          visible += 1;
          pkgVisible += 1;
        }
      });
      pkg.classList.toggle("hidden", pkgVisible === 0);
    });
    count.textContent = `${visible} of ${items.length} entries`;
    if (empty) empty.classList.toggle("on", visible === 0);
  }

  pills.forEach((pill) => {
    pill.addEventListener("click", () => {
      activePkg = pill.dataset.filterPkg || "";
      pills.forEach((p) => {
        const on = p === pill;
        p.classList.toggle("on", on);
        p.setAttribute("aria-pressed", String(on));
      });
      update();
    });
  });

  input.addEventListener("input", update);
  update();
})();
