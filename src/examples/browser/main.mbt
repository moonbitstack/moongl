// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Mutable lab state: an undirected edge list in COO form plus one scalar
/// feature per node. Everything the page shows is computed here by moongl's
/// own CSR conversion and sparse scatter operators; JavaScript only paints.

///|
priv struct Lab {
  mut preset : Int32
  mut pairs : Array[(Int32, Int32)]
  mut feat : Array[Double]
}

///|
let node_count : Int32 = 10

///|
let init_pairs : Array[(Int32, Int32)] = [
  (0, 1),
  (1, 2),
  (2, 3),
  (0, 4),
  (1, 4),
  (1, 5),
  (2, 5),
  (2, 6),
  (3, 6),
  (4, 5),
  (4, 7),
  (5, 6),
  (5, 8),
  (6, 9),
  (7, 8),
  (8, 9),
]

///|
let init_feat : Array[Double] = [
  0.25, 0.80, 0.45, 0.72, 0.34, 0.90, 0.58, 0.18, 0.52, 0.74,
]

///|
let ring_pairs : Array[(Int32, Int32)] = [
  (0, 1),
  (1, 2),
  (2, 3),
  (3, 4),
  (4, 5),
  (5, 6),
  (6, 7),
  (7, 8),
  (8, 9),
  (9, 0),
]

///|
let ring_feat : Array[Double] = [
  0.92, 0.20, 0.65, 0.30, 0.84, 0.18, 0.72, 0.40, 0.88, 0.26,
]

///|
let bridge_pairs : Array[(Int32, Int32)] = [
  (0, 1),
  (0, 2),
  (1, 2),
  (1, 4),
  (2, 4),
  (3, 4),
  (0, 3),
  (4, 5),
  (5, 6),
  (5, 7),
  (6, 7),
  (6, 9),
  (7, 9),
  (8, 9),
  (5, 8),
]

///|
let bridge_feat : Array[Double] = [
  0.16, 0.22, 0.28, 0.14, 0.38, 0.78, 0.86, 0.92, 0.74, 0.88,
]

///|
let star_pairs : Array[(Int32, Int32)] = [
  (0, 1),
  (0, 2),
  (0, 3),
  (0, 4),
  (0, 5),
  (0, 6),
  (0, 7),
  (0, 8),
  (0, 9),
]

///|
let star_feat : Array[Double] = [
  0.50, 0.94, 0.20, 0.82, 0.14, 0.76, 0.28, 0.88, 0.32, 0.68,
]

///|
fn preset_data(id : Int32) -> (Array[(Int32, Int32)], Array[Double]) {
  if id == 1 {
    (ring_pairs.copy(), ring_feat.copy())
  } else if id == 2 {
    (bridge_pairs.copy(), bridge_feat.copy())
  } else if id == 3 {
    (star_pairs.copy(), star_feat.copy())
  } else {
    (init_pairs.copy(), init_feat.copy())
  }
}

///|
let lab : Lab = { preset: 0, pairs: init_pairs.copy(), feat: init_feat.copy(), }

///|
fn directed(l : Lab) -> (Array[Int32], Array[Int32]) {
  let src : Array[Int32] = []
  let dst : Array[Int32] = []
  for p in l.pairs {
    let (a, b) = p
    src.push(a)
    dst.push(b)
    src.push(b)
    dst.push(a)
  }
  (src, dst)
}

///|
fn with_self_loops(
  src : Array[Int32],
  dst : Array[Int32],
) -> (Array[Int32], Array[Int32]) {
  let s = src.copy()
  let d = dst.copy()
  for i = 0; i < node_count; i = i + 1 {
    s.push(i)
    d.push(i)
  }
  (s, d)
}

///|
fn num(v : Double) -> String {
  let r = @math.round(v * 1000.0) / 1000.0
  "\{r}"
}

///|
fn doubles_json(xs : Array[Double]) -> String {
  let parts : Array[String] = []
  for v in xs {
    parts.push(num(v))
  }
  "[" + parts.join(", ") + "]"
}

///|
fn ints_json(xs : Array[Int32]) -> String {
  let parts : Array[String] = []
  for v in xs {
    parts.push(v.to_string())
  }
  "[" + parts.join(", ") + "]"
}

///|
fn pairs_json(ps : Array[(Int32, Int32)]) -> String {
  let parts : Array[String] = []
  for p in ps {
    let (a, b) = p
    parts.push("[" + a.to_string() + ", " + b.to_string() + "]")
  }
  "[" + parts.join(", ") + "]"
}

///|
fn csr_json(l : Lab) -> (String, String) {
  let (src, dst) = directed(l)
  try {
    let x = @jax_spec.Tensor::ones([node_count, 1])
    let g = @moongl.GraphData::new(node_count, src, dst, x)
    let (row_ptr, col_idx) = g.to_csr()
    (ints_json(row_ptr), ints_json(col_idx))
  } catch {
    _ => ("[]", "[]")
  }
}

///|
fn state_fields(l : Lab) -> String {
  let (row_ptr, col_idx) = csr_json(l)
  "\"n\":" +
  node_count.to_string() +
  ",\"preset\":" +
  l.preset.to_string() +
  ",\"features\":" +
  doubles_json(l.feat) +
  ",\"pairs\":" +
  pairs_json(l.pairs) +
  ",\"row_ptr\":" +
  row_ptr +
  ",\"col_idx\":" +
  col_idx
}

///|
fn state_json(l : Lab) -> String {
  "{" + state_fields(l) + "}"
}

///|
fn clamp01(v : Double) -> Double {
  if v < 0.0 {
    0.0
  } else if v > 1.0 {
    1.0
  } else {
    v
  }
}

///|
fn same_edge(p : (Int32, Int32), a : Int32, b : Int32) -> Bool {
  let (x, y) = p
  (x == a && y == b) || (x == b && y == a)
}

///|
fn degree(l : Lab, node : Int32) -> Int32 {
  let mut count = 0
  for p in l.pairs {
    let (a, b) = p
    if a == node || b == node {
      count = count + 1
    }
  }
  count
}

///|
fn attention_weights(l : Lab) -> Array[Double] {
  let (src, dst) = directed(l)
  let (s2, d2) = with_self_loops(src, dst)
  let e = s2.length()
  let vals : Array[Double] = []
  for i = 0; i < e; i = i + 1 {
    vals.push(l.feat[s2[i].to_int()])
  }
  try {
    let logits = @jax_spec.Tensor::from_array(vals, shape=[e, 1])
    let w = @moongl.scatter_softmax(logits, d2, node_count)
    w.to_doubles()
  } catch {
    _ => Array::make(e, 0.0)
  }
}

///|
#export_name("state")
pub fn state() -> String {
  state_json(lab)
}

///|
#export_name("reset")
pub fn reset() -> String {
  let (p, f) = preset_data(lab.preset)
  lab.pairs = p
  lab.feat = f
  state_json(lab)
}

///|
#export_name("set_preset")
pub fn set_preset(preset : Int32) -> String {
  let id = if preset >= 0 && preset <= 3 { preset } else { 0 }
  lab.preset = id
  let (p, f) = preset_data(id)
  lab.pairs = p
  lab.feat = f
  state_json(lab)
}

///|
#export_name("set_feature")
pub fn set_feature(node : Int32, value : Double) -> String {
  let i = node.to_int()
  if i >= 0 && i < node_count.to_int() {
    lab.feat[i] = clamp01(value)
  }
  state_json(lab)
}

///|
#export_name("toggle_edge")
pub fn toggle_edge(a : Int32, b : Int32) -> String {
  if a != b && a >= 0 && a < node_count && b >= 0 && b < node_count {
    let mut found = false
    for p in lab.pairs {
      if same_edge(p, a, b) {
        found = true
      }
    }
    if found {
      let next : Array[(Int32, Int32)] = []
      for p in lab.pairs {
        if !same_edge(p, a, b) {
          next.push(p)
        }
      }
      lab.pairs = next
    } else {
      lab.pairs.push((a, b))
    }
  }
  state_json(lab)
}

///|
#export_name("attention")
pub fn attention() -> String {
  let w = attention_weights(lab)
  let weights : Array[Double] = []
  for k = 0; k < lab.pairs.length(); k = k + 1 {
    weights.push((w[2 * k] + w[2 * k + 1]) / 2.0)
  }
  "{\"pairs\":" +
  pairs_json(lab.pairs) +
  ",\"weights\":" +
  doubles_json(weights) +
  "}"
}

///|
#export_name("step")
pub fn step(mode : Int32, target : Int32) -> String {
  if target < 0 || target >= node_count {
    return state_json(lab)
  }
  let (base_src, base_dst) = directed(lab)
  let (s2, d2) = with_self_loops(base_src, base_dst)
  let e = s2.length()
  let vals : Array[Double] = []
  for i = 0; i < e; i = i + 1 {
    vals.push(lab.feat[s2[i].to_int()])
  }
  let t = target.to_int()
  let old = lab.feat[t]
  let mut new_val = old
  let sources : Array[Int32] = []
  let weights : Array[Double] = []
  try {
    let msgs = @jax_spec.Tensor::from_array(vals, shape=[e, 1])
    if mode == 0 {
      let out = @moongl.scatter_mean(msgs, d2, node_count)
      new_val = out.to_doubles()[t]
      let share = 1.0 / (degree(lab, target).to_double() + 1.0)
      for k = 0; k < base_src.length(); k = k + 1 {
        if base_dst[k] == target {
          sources.push(base_src[k])
          weights.push(share)
        }
      }
    } else if mode == 1 {
      let logits = @jax_spec.Tensor::from_array(vals, shape=[e, 1])
      let attn = @moongl.scatter_softmax(logits, d2, node_count)
      let weighted = attn * msgs
      let out = @moongl.scatter_add(weighted, d2, node_count)
      new_val = out.to_doubles()[t]
      let attn_vals = attn.to_doubles()
      for k = 0; k < base_src.length(); k = k + 1 {
        if base_dst[k] == target {
          sources.push(base_src[k])
          weights.push(attn_vals[k])
        }
      }
    } else {
      let deg = degree(lab, target)
      if deg > 0 && base_src.length() > 0 {
        let nbr_vals : Array[Double] = []
        for k = 0; k < base_src.length(); k = k + 1 {
          nbr_vals.push(lab.feat[base_src[k].to_int()])
        }
        let nbr_msgs = @jax_spec.Tensor::from_array(nbr_vals, shape=[
          base_src.length(),
          1,
        ])
        let nbr_mean = @moongl.scatter_mean(nbr_msgs, base_dst, node_count)
        new_val = 0.5 * old + 0.5 * nbr_mean.to_doubles()[t]
        let share = 0.5 / deg.to_double()
        for k = 0; k < base_src.length(); k = k + 1 {
          if base_dst[k] == target {
            sources.push(base_src[k])
            weights.push(share)
          }
        }
      } else {
        new_val = old
      }
    }
    lab.feat[t] = new_val
  } catch {
    _ => ()
  }
  "{" +
  state_fields(lab) +
  ",\"node\":" +
  target.to_string() +
  ",\"old\":" +
  num(old) +
  ",\"new\":" +
  num(new_val) +
  ",\"sources\":" +
  ints_json(sources) +
  ",\"weights\":" +
  doubles_json(weights) +
  "}"
}
