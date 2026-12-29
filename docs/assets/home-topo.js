// moongl homepage live topology specimen — powered by the compiled MoonBit
// engine (docs/engine/moongl.js via engine-client.js). No hand-written math.

import { createEngine } from "./engine-client.js";

const POS = [
  [104, 72], [238, 44], [380, 76], [516, 56], [142, 194],
  [288, 158], [428, 198], [94, 304], [312, 286], [508, 300],
];
const SVGNS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

const svg = $("home-graph");
if (svg) {
  const engine = createEngine();
  const edgesG = $("home-edges");
  const pulsesG = $("home-pulses");
  const nodesG = $("home-nodes");
  const stepBtn = $("home-step");
  const resetBtn = $("home-reset");
  const nodeEl = $("home-node");
  const valEl = $("home-val");
  const sliceEl = $("home-slice");
  const noteEl = $("home-note");
  const modeBtns = Array.from(document.querySelectorAll(".topo-mode"));

  const nodeEls = [];
  const labelEls = [];
  const haloEls = [];

  let state = null;
  let selected = 5;
  let mode = 0; // 0 GCN mean, 1 GAT attention, 2 GraphSAGE
  let busy = false;
  let noteOverride = "";

  const keyOf = (a, b) => (a < b ? `${a}-${b}` : `${b}-${a}`);

  POS.forEach((p, i) => {
    const g = document.createElementNS(SVGNS, "g");
    g.setAttribute("transform", `translate(${p[0]},${p[1]})`);
    const halo = document.createElementNS(SVGNS, "circle");
    halo.setAttribute("class", "topo-halo");
    halo.setAttribute("cx", 0);
    halo.setAttribute("cy", 0);
    const c = document.createElementNS(SVGNS, "circle");
    c.setAttribute("class", "topo-node");
    c.setAttribute("cx", 0);
    c.setAttribute("cy", 0);
    c.setAttribute("tabindex", "0");
    c.setAttribute("role", "button");
    c.setAttribute("aria-label", `Inspect node ${i}`);
    c.addEventListener("click", () => selectNode(i));
    c.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectNode(i);
      }
    });
    const t = document.createElementNS(SVGNS, "text");
    t.setAttribute("class", "topo-idx");
    t.textContent = String(i);
    g.append(halo, c, t);
    nodesG.appendChild(g);
    nodeEls.push(c);
    labelEls.push(t);
    haloEls.push(halo);
  });

  function paint() {
    if (!state) return;
    const { features, pairs, row_ptr, col_idx, edgeWeights } = state;
    edgesG.replaceChildren();
    pairs.forEach(([a, b]) => {
      const line = document.createElementNS(SVGNS, "line");
      line.setAttribute("x1", POS[a][0]);
      line.setAttribute("y1", POS[a][1]);
      line.setAttribute("x2", POS[b][0]);
      line.setAttribute("y2", POS[b][1]);
      line.setAttribute("class", "topo-edge");
      line.dataset.key = keyOf(a, b);
      if (a === selected || b === selected) line.classList.add("active");
      if (mode === 1 && edgeWeights) {
        const w = edgeWeights.get(keyOf(a, b)) || 0;
        line.style.strokeWidth = (0.7 + w * 1.5).toFixed(2);
        line.style.opacity = (0.16 + w * 0.58).toFixed(2);
      }
      edgesG.appendChild(line);
    });

    features.forEach((h, i) => {
      const r = 7 + h * 7.5;
      nodeEls[i].setAttribute("r", r.toFixed(1));
      nodeEls[i].setAttribute("fill-opacity", (0.2 + h * 0.8).toFixed(2));
      nodeEls[i].classList.toggle("sel", i === selected);
      nodeEls[i].setAttribute("aria-pressed", String(i === selected));
      haloEls[i].setAttribute("r", (r + 5).toFixed(1));
      haloEls[i].classList.toggle("on", i === selected);
      labelEls[i].setAttribute("y", (r + 13).toFixed(1));
    });

    const start = row_ptr[selected];
    const end = row_ptr[selected + 1];
    const slice = col_idx.slice(start, end);
    nodeEl.textContent = String(selected).padStart(2, "0");
    valEl.textContent = features[selected].toFixed(3);
    sliceEl.textContent = `col_idx[${start}:${end}] = [${slice.join(", ")}]`;
    noteEl.textContent =
      noteOverride ||
      `1-hop neighbourhood has ${slice.length} incoming edges from ${pairs.length} COO pairs.`;
  }

  async function refreshAttention() {
    const raw = JSON.parse(await engine.call("attention"));
    const max = Math.max(...raw.weights, 0.0001);
    return new Map(raw.pairs.map(([a, b], k) => [keyOf(a, b), raw.weights[k] / max]));
  }

  async function applyState(json, clearNote = false) {
    state = JSON.parse(json);
    if (clearNote) noteOverride = "";
    if (mode === 1) state.edgeWeights = await refreshAttention();
    else delete state.edgeWeights;
    paint();
  }

  function selectNode(i) {
    if (!state || i < 0 || i >= POS.length) return;
    selected = i;
    noteOverride = "";
    paint();
  }

  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

  function pulse(src, tgt, dur) {
    return new Promise((resolve) => {
      const [x1, y1] = POS[src];
      const [x2, y2] = POS[tgt];
      const c = document.createElementNS(SVGNS, "circle");
      c.setAttribute("class", "topo-pulse");
      c.setAttribute("r", "2.6");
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

  stepBtn.addEventListener("click", async () => {
    if (busy || !state) return;
    busy = true;
    stepBtn.disabled = true;
    const target = selected;
    const res = JSON.parse(await engine.call("step", mode, target));
    await Promise.all(res.sources.map((src, k) => pulse(src, target, 380 + k * 45)));
    const label = mode === 0 ? "GCN mean" : mode === 1 ? "GAT attention" : "GraphSAGE";
    noteOverride = `${label}: h[${target}] ${res.old.toFixed(3)} → ${res.new.toFixed(3)}`;
    state = res;
    if (mode === 1) state.edgeWeights = await refreshAttention();
    paint();
    stepBtn.disabled = false;
    busy = false;
  });

  resetBtn.addEventListener("click", async () => {
    if (busy) return;
    busy = true;
    selected = 5;
    await applyState(await engine.call("reset"), true);
    busy = false;
  });

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      mode = Number(btn.dataset.mode);
      modeBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      noteOverride = "";
      if (state) await applyState(JSON.stringify(state));
    });
  });

  (async function boot() {
    try {
      await applyState(await engine.call("state"), true);
      stepBtn.disabled = false;
      resetBtn.disabled = false;
    } catch (err) {
      noteEl.textContent =
        "Build the browser engine with: moon build --target js --release src/examples/browser";
      console.error(err);
    }
  })();
}
