/* moongl lab — a ten-node sparse graph with live CSR/COO message passing.
 *
 * Nodes carry one scalar feature. "GCN · mean" averages over N(v) ∪ {v};
 * "GAT · attention" uses a softmax over the same sources. Colours come from
 * CSS variables (fill-opacity over --ink), so both themes work without
 * JavaScript colour plumbing.
 */
(() => {
  "use strict";
  const POS = [
    [110, 92], [252, 56], [402, 96], [548, 72], [152, 242],
    [306, 196], [452, 246], [96, 386], [332, 356], [546, 376],
  ];
  const PAIRS = [
    [0, 1], [1, 2], [2, 3], [0, 4], [1, 4], [1, 5], [2, 5], [2, 6],
    [3, 6], [4, 5], [4, 7], [5, 6], [5, 8], [6, 9], [7, 8], [8, 9],
  ];
  const N = POS.length;
  const H0 = [0.25, 0.80, 0.45, 0.72, 0.34, 0.90, 0.58, 0.18, 0.52, 0.74];

  const nbrs = Array.from({ length: N }, () => []);
  PAIRS.forEach(([a, b]) => { nbrs[a].push(b); nbrs[b].push(a); });
  nbrs.forEach((list) => list.sort((p, q) => p - q));

  const rowPtr = [0];
  nbrs.forEach((list) => rowPtr.push(rowPtr[rowPtr.length - 1] + list.length));
  const colIdx = [];
  nbrs.forEach((list) => colIdx.push(...list));

  let H = H0.slice();
  let mode = "gcn";
  let current = -1;
  let busy = false;
  let running = false;
  let timer = null;

  const SVGNS = "http://www.w3.org/2000/svg";
  const graph = document.getElementById("graph");
  const edgesG = document.getElementById("edges");
  const nodesG = document.getElementById("nodes");
  const pulsesG = document.getElementById("pulses");
  const edgeEls = [];
  const nodeEls = [];
  const labelEls = [];
  const ringEls = [];

  PAIRS.forEach(([a, b]) => {
    const line = document.createElementNS(SVGNS, "line");
    line.setAttribute("x1", POS[a][0]);
    line.setAttribute("y1", POS[a][1]);
    line.setAttribute("x2", POS[b][0]);
    line.setAttribute("y2", POS[b][1]);
    line.setAttribute("class", "edge");
    edgesG.appendChild(line);
    edgeEls.push({ el: line, a, b });
  });

  POS.forEach((p, i) => {
    const g = document.createElementNS(SVGNS, "g");
    g.setAttribute("transform", `translate(${p[0]},${p[1]})`);
    const ring = document.createElementNS(SVGNS, "circle");
    ring.setAttribute("class", "node-ring");
    ring.setAttribute("cx", 0);
    ring.setAttribute("cy", 0);
    ring.setAttribute("r", 24);
    const c = document.createElementNS(SVGNS, "circle");
    c.setAttribute("class", "node-val");
    c.setAttribute("cx", 0);
    c.setAttribute("cy", 0);
    c.addEventListener("click", () => stepNode(i));
    const t = document.createElementNS(SVGNS, "text");
    t.setAttribute("class", "node-idx");
    t.textContent = String(i);
    g.append(ring, c, t);
    nodesG.appendChild(g);
    nodeEls.push(c);
    labelEls.push(t);
    ringEls.push(ring);
  });

  function weightsFor(i) {
    const sources = [i, ...nbrs[i]];
    const raw = sources.map((k) => (mode === "gcn" ? 1 : Math.exp(H[k] * 2.6)));
    const sum = raw.reduce((a, b) => a + b, 0);
    return { sources, w: raw.map((x) => x / sum) };
  }

  function renderNode(i, pop) {
    const r = 9 + H[i] * 9;
    nodeEls[i].setAttribute("r", r.toFixed(1));
    nodeEls[i].setAttribute("fill-opacity", (0.14 + H[i] * 0.86).toFixed(2));
    labelEls[i].setAttribute("y", (r + 15).toFixed(1));
    ringEls[i].setAttribute("r", (r + 8).toFixed(1));
    if (pop) {
      ringEls[i].classList.remove("pop");
      void ringEls[i].getBoundingClientRect();
      ringEls[i].classList.add("pop");
    }
  }

  function renderEdges() {
    if (graph) graph.dataset.mode = mode;
    edgeEls.forEach(({ el, a, b }) => {
      el.classList.remove("active");
      if (mode === "gat") {
        const wa = weightsFor(b);
        const wb = weightsFor(a);
        const s = (wa.w[wa.sources.indexOf(a)] + wb.w[wb.sources.indexOf(b)]) / 2;
        el.style.strokeWidth = (0.6 + s * 14).toFixed(2);
        el.style.opacity = (0.08 + s * 1.7).toFixed(2);
      } else {
        el.style.strokeWidth = "";
        el.style.opacity = "";
      }
    });
  }

  function renderRowPtr(i) {
    document.getElementById("rowptr").innerHTML = rowPtr
      .map((v, k) =>
        `<span data-k="${k}" class="${k === i || k === i + 1 ? "hl" : ""}">${v}</span>`)
      .join(", ");
  }

  function resetLedger() {
    renderRowPtr(-1);
    document.getElementById("colslice").textContent = "col_idx[ · : · ] = [ ]";
    document.getElementById("note").textContent = "Click a node or press Step to propagate.";
  }

  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

  function spawnPulse(src, tgt, dur, weight) {
    return new Promise((resolve) => {
      if (src === tgt) return resolve();
      const [x1, y1] = POS[src];
      const [x2, y2] = POS[tgt];
      const c = document.createElementNS(SVGNS, "circle");
      c.setAttribute("class", "pulse");
      c.setAttribute("r", (2 + weight * 2.4).toFixed(1));
      pulsesG.appendChild(c);
      const t0 = performance.now();
      (function frame(t) {
        const p = Math.min(1, (t - t0) / dur);
        const e = ease(p);
        c.setAttribute("cx", (x1 + (x2 - x1) * e).toFixed(1));
        c.setAttribute("cy", (y1 + (y2 - y1) * e).toFixed(1));
        c.setAttribute("opacity", p > 0.85 ? ((1 - p) / 0.15).toFixed(2) : "1");
        if (p < 1) requestAnimationFrame(frame);
        else {
          c.remove();
          resolve();
        }
      })(t0);
    });
  }

  async function stepNode(i) {
    if (busy) return;
    busy = true;
    current = i;
    renderRowPtr(i);
    const { sources, w } = weightsFor(i);
    const slice = colIdx.slice(rowPtr[i], rowPtr[i + 1]);
    document.getElementById("colslice").textContent =
      `col_idx[${rowPtr[i]}:${rowPtr[i + 1]}] = [${slice.join(", ")}]`;
    document.getElementById("note").textContent =
      `Aggregating ${sources.length} sources into node ${i}.`;
    edgeEls.forEach(({ el, a, b }) => {
      el.classList.remove("active");
      if (a === i || b === i) el.classList.add("active");
    });
    await Promise.all(sources.map((s, k) => spawnPulse(s, i, 480 + k * 55, w[k])));
    const old = H[i];
    H[i] = sources.reduce((acc, s, k) => acc + w[k] * H[s], 0);
    renderNode(i, true);
    document.getElementById("note").textContent =
      `h[${i}] ${old.toFixed(2)} → ${H[i].toFixed(2)} · ` +
      sources.map((s, k) => `${s}:${w[k].toFixed(2)}`).join(" ");
    renderEdges();
    busy = false;
  }

  const nextNode = () => (current < 0 ? 0 : (current + 1) % N);
  const stepBtn = document.getElementById("btnStep");
  const runBtn = document.getElementById("btnRun");
  const resetBtn = document.getElementById("btnReset");

  stepBtn.addEventListener("click", () => {
    if (!running) stepNode(nextNode());
  });

  runBtn.addEventListener("click", () => {
    if (running) {
      running = false;
      clearInterval(timer);
      runBtn.textContent = "Run";
      return;
    }
    running = true;
    runBtn.textContent = "Pause";
    stepNode(nextNode());
    timer = setInterval(() => {
      if (!busy) stepNode(nextNode());
    }, 900);
  });

  resetBtn.addEventListener("click", () => {
    running = false;
    clearInterval(timer);
    busy = false;
    runBtn.textContent = "Run";
    H = H0.slice();
    current = -1;
    resetLedger();
    H.forEach((_, i) => renderNode(i, false));
    renderEdges();
  });

  document.querySelectorAll(".mode").forEach((btn) => {
    btn.addEventListener("click", () => {
      mode = btn.dataset.mode;
      document.querySelectorAll(".mode").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn)));
      document.getElementById("badgeGcn").classList.toggle("on", mode === "gcn");
      document.getElementById("badgeGat").classList.toggle("on", mode === "gat");
      renderEdges();
    });
  });

  H.forEach((_, i) => renderNode(i, false));
  resetLedger();
  renderEdges();
})();
