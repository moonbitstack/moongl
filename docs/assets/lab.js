// moongl lab — paints a ten-node graph whose numbers all come from the
// compiled engine (docs/engine/moongl.js, built from src/examples/browser/).
// Supports topology presets (Default, Ring, Bridge, Star) and three
// aggregation modes: GCN mean, GAT attention and GraphSAGE self+neighbour.

import { createEngine } from "./engine-client.js";

const PRESET_POS = {
  0: [
    [110, 92], [252, 56], [402, 96], [548, 72], [152, 242],
    [306, 196], [452, 246], [96, 386], [332, 356], [546, 376],
  ],
  1: Array.from({ length: 10 }, (_, i) => {
    const a = (i / 10) * Math.PI * 2 - Math.PI / 2;
    return [Math.round(320 + 210 * Math.cos(a)), Math.round(230 + 168 * Math.sin(a))];
  }),
  2: [
    [96, 130], [186, 86], [190, 210], [92, 290], [260, 230],
    [380, 230], [450, 140], [544, 110], [462, 340], [552, 286],
  ],
  3: [
    [320, 230],
    ...Array.from({ length: 9 }, (_, i) => {
      const a = (i / 9) * Math.PI * 2 - Math.PI / 2;
      return [Math.round(320 + 204 * Math.cos(a)), Math.round(230 + 166 * Math.sin(a))];
    }),
  ],
};

const SVGNS = "http://www.w3.org/2000/svg";

const $ = (id) => document.getElementById(id);
const engine = createEngine();
const edgesG = $("edges");
const nodesG = $("nodes");
const pulsesG = $("pulses");

const nodeGs = [];
const nodeEls = [];
const labelEls = [];
const haloEls = [];
const ringEls = [];

let state = null;
let preset = 0; // 0 Default, 1 Ring, 2 Bridge, 3 Star
let selected = 0;
let mode = 0; // 0 GCN mean, 1 GAT attention, 2 GraphSAGE
let busy = false;
let running = false;
let timer = null;
let noteOverride = "";

function posOf(i) {
  return (PRESET_POS[preset] || PRESET_POS[0])[i];
}

/* ---------- static node scaffolding (repositioned per preset) ---------- */
for (let i = 0; i < 10; i += 1) {
  const p = posOf(i);
  const g = document.createElementNS(SVGNS, "g");
  g.setAttribute("transform", `translate(${p[0]},${p[1]})`);
  const halo = document.createElementNS(SVGNS, "circle");
  halo.setAttribute("class", "node-halo");
  halo.setAttribute("cx", 0);
  halo.setAttribute("cy", 0);
  const ring = document.createElementNS(SVGNS, "circle");
  ring.setAttribute("class", "node-ring");
  ring.setAttribute("cx", 0);
  ring.setAttribute("cy", 0);
  ring.setAttribute("r", 24);
  const c = document.createElementNS(SVGNS, "circle");
  c.setAttribute("class", "node-val");
  c.setAttribute("cx", 0);
  c.setAttribute("cy", 0);
  c.setAttribute("tabindex", "0");
  c.setAttribute("role", "button");
  c.setAttribute("aria-label", `Node ${i}`);
  c.addEventListener("click", () => selectNode(i));
  c.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      selectNode(i);
    }
  });
  const t = document.createElementNS(SVGNS, "text");
  t.setAttribute("class", "node-idx");
  t.textContent = String(i);
  g.append(halo, ring, c, t);
  nodesG.appendChild(g);
  nodeGs.push(g);
  nodeEls.push(c);
  labelEls.push(t);
  haloEls.push(halo);
  ringEls.push(ring);
}

/* ---------- paint ---------- */
const keyOf = (a, b) => (a < b ? `${a}-${b}` : `${b}-${a}`);

function paint() {
  if (!state) return;
  const { features, pairs, row_ptr, col_idx, edgeWeights } = state;

  // reposition nodes when switching topology presets
  for (let i = 0; i < 10; i += 1) {
    const p = posOf(i);
    nodeGs[i].setAttribute("transform", `translate(${p[0]},${p[1]})`);
  }

  // edges: one hairline per COO pair, GAT weights thicken the line
  edgesG.replaceChildren();
  pairs.forEach(([a, b]) => {
    const p1 = posOf(a);
    const p2 = posOf(b);
    const line = document.createElementNS(SVGNS, "line");
    line.setAttribute("x1", p1[0]);
    line.setAttribute("y1", p1[1]);
    line.setAttribute("x2", p2[0]);
    line.setAttribute("y2", p2[1]);
    line.setAttribute("class", "edge");
    line.dataset.key = keyOf(a, b);
    if (mode === 1 && edgeWeights) {
      const w = edgeWeights.get(keyOf(a, b)) || 0;
      line.style.strokeWidth = (0.7 + w * 1.6).toFixed(2);
      line.style.opacity = (0.14 + w * 0.62).toFixed(2);
    }
    edgesG.appendChild(line);
  });

  // nodes: radius and opacity encode the scalar feature
  features.forEach((h, i) => {
    const r = 9 + h * 9;
    nodeEls[i].setAttribute("r", r.toFixed(1));
    nodeEls[i].setAttribute("fill-opacity", (0.18 + h * 0.82).toFixed(2));
    labelEls[i].setAttribute("y", (r + 15).toFixed(1));
    haloEls[i].setAttribute("r", (r + 6).toFixed(1));
    haloEls[i].classList.toggle("on", i === selected);
    nodeEls[i].classList.toggle("sel", i === selected);
    nodeEls[i].setAttribute("aria-pressed", String(i === selected));
  });

  // side panel
  $("selNode").textContent = String(selected).padStart(2, "0");
  $("selValue").textContent = features[selected].toFixed(3);
  const slider = $("feat");
  if (document.activeElement !== slider) slider.value = String(features[selected]);

  $("rowptr").innerHTML = row_ptr
    .map((v, k) =>
      `<span class="${k === selected || k === selected + 1 ? "hl" : ""}">${v}</span>`)
    .join(", ");
  const slice = col_idx.slice(row_ptr[selected], row_ptr[selected + 1]);
  $("colslice").textContent =
    `col_idx[${row_ptr[selected]}:${row_ptr[selected + 1]}] = [${slice.join(", ")}]`;
  $("note").textContent = noteOverride ||
    `${slice.length} incoming neighbours of node ${selected}; ${pairs.length} COO edges.`;
}

/* ---------- engine round-trips ---------- */
async function refreshAttention() {
  const raw = JSON.parse(await engine.call("attention"));
  const max = Math.max(...raw.weights, 0.0001);
  return new Map(raw.pairs.map(([a, b], k) => [keyOf(a, b), raw.weights[k] / max]));
}

async function applyState(json, { clearNote = false } = {}) {
  state = JSON.parse(json);
  if (typeof state.preset === "number") preset = state.preset;
  if (clearNote) noteOverride = "";
  if (mode === 1) state.edgeWeights = await refreshAttention();
  else delete state.edgeWeights;
  paint();
}

function selectNode(i) {
  if (i < 0 || i >= 10) return;
  selected = i;
  noteOverride = `selected node ${i}: h = ${state.features[i].toFixed(3)}`;
  paint();
}

const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

function pulse(src, tgt, dur, radius) {
  return new Promise((resolve) => {
    const [x1, y1] = posOf(src);
    const [x2, y2] = posOf(tgt);
    const c = document.createElementNS(SVGNS, "circle");
    c.setAttribute("class", "pulse");
    c.setAttribute("r", radius.toFixed(1));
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

async function stepSelected() {
  if (busy || !state) return;
  busy = true;
  const target = selected;
  const res = JSON.parse(await engine.call("step", mode, target));

  // Highlight the edges that feed this node and let pulses travel along them.
  edgesG.querySelectorAll(".edge").forEach((line) => line.classList.remove("active"));
  const maxW = Math.max(...res.weights, 0.0001);
  res.sources.forEach((src) => {
    const line = edgesG.querySelector(`.edge[data-key="${keyOf(src, target)}"]`);
    if (line) line.classList.add("active");
  });
  await Promise.all(
    res.sources.map((src, k) =>
      pulse(src, target, 460 + k * 55, 1.7 + (res.weights[k] / maxW) * 2.3)),
  );
  ringEls[target].classList.remove("pop");
  void ringEls[target].getBoundingClientRect();
  ringEls[target].classList.add("pop");

  const breakdown = res.sources
    .map((s, k) => `${s}:${res.weights[k].toFixed(2)}`)
    .join(" ");
  const selfNote = mode === 2 ? "self:0.50 " : "";
  noteOverride =
    `h[${target}] ${res.old.toFixed(3)} → ${res.new.toFixed(3)} · ${selfNote}${breakdown}`;
  state = res;
  if (mode === 1) state.edgeWeights = await refreshAttention();
  paint();
  busy = false;
}

/* ---------- controls ---------- */
$("feat").addEventListener("input", async (e) => {
  if (!state || busy) return;
  const value = Number(e.target.value);
  const json = await engine.call("set_feature", selected, value);
  const next = JSON.parse(json);
  next.edgeWeights = mode === 1 ? await refreshAttention() : undefined;
  state = next;
  noteOverride = `edited h[${selected}] → ${value.toFixed(2)}`;
  paint();
});

$("btnEdge").addEventListener("click", async () => {
  if (busy || !state) return;
  const a = Number($("edge-a").value);
  const b = Number($("edge-b").value);
  const had = state.pairs.some(([x, y]) => (x === a && y === b) || (x === b && y === a));
  const json = await engine.call("toggle_edge", a, b);
  const next = JSON.parse(json);
  noteOverride = had
    ? `removed COO edge ${a} — ${b}`
    : `added COO edge ${a} — ${b} (now ${next.pairs.length} edges)`;
  await applyState(json);
});

$("btnStep").addEventListener("click", () => {
  if (!running) stepSelected();
});

$("btnRun").addEventListener("click", () => {
  if (running) {
    running = false;
    clearInterval(timer);
    $("btnRun").textContent = "Run";
    return;
  }
  running = true;
  $("btnRun").textContent = "Pause";
  stepSelected();
  let next = (selected + 1) % 10;
  timer = setInterval(() => {
    if (busy) return;
    selected = next;
    next = (selected + 1) % 10;
    stepSelected();
  }, 900);
});

$("btnReset").addEventListener("click", async () => {
  running = false;
  clearInterval(timer);
  $("btnRun").textContent = "Run";
  busy = false;
  selected = 0;
  await applyState(await engine.call("reset"), { clearNote: true });
});

document.querySelectorAll(".preset").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (running) {
      running = false;
      clearInterval(timer);
      $("btnRun").textContent = "Run";
    }
    busy = false;
    preset = Number(btn.dataset.preset);
    selected = 0;
    document.querySelectorAll(".preset").forEach((b) =>
      b.setAttribute("aria-pressed", String(b === btn)));
    await applyState(await engine.call("set_preset", preset), { clearNote: true });
  });
});

document.querySelectorAll(".mode").forEach((btn) => {
  btn.addEventListener("click", async () => {
    mode = Number(btn.dataset.mode);
    document.querySelectorAll(".mode").forEach((b) =>
      b.setAttribute("aria-pressed", String(b === btn)));
    $("badgeGcn").classList.toggle("on", mode === 0);
    $("badgeGat").classList.toggle("on", mode === 1);
    const badgeSage = $("badgeSage");
    if (badgeSage) badgeSage.classList.toggle("on", mode === 2);
    noteOverride = "";
    if (state) await applyState(JSON.stringify(state));
  });
});

/* ---------- boot ---------- */
for (let i = 0; i < 10; i += 1) {
  const a = document.createElement("option");
  a.value = String(i);
  a.textContent = String(i).padStart(2, "0");
  const b = a.cloneNode(true);
  $("edge-a").appendChild(a);
  $("edge-b").appendChild(b);
}
$("edge-a").value = "0";
$("edge-b").value = "1";
$("btnEdge").disabled = true;

(async function boot() {
  try {
    await applyState(await engine.call("state"), { clearNote: true });
    $("btnEdge").disabled = false;
    $("feat").disabled = false;
  } catch (err) {
    $("note").textContent =
      "The compiled engine is missing. Build it with: moon build --target js --release src/examples/browser";
    console.error(err);
  }
})();
