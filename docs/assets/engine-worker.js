// Runs the compiled moongl engine off the main thread. Built by docs.yml from
// src/examples/browser/ into ../engine/moongl.js; the page never re-implements
// a message-passing step, it only paints what these calls answer.

import * as engine from "../engine/moongl.js";

self.onmessage = (ev) => {
  const { id, cmd, args } = ev.data || {};
  if (!id || typeof engine[cmd] !== "function") {
    self.postMessage({ id, error: "unknown engine command" });
    return;
  }
  try {
    const result = engine[cmd](...(args || []));
    self.postMessage({ id, result });
  } catch (err) {
    self.postMessage({ id, error: String(err && err.message ? err.message : err) });
  }
};
