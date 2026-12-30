// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Static-shape padded graph batch (`Jraph` `pad_with_graphs`) eliminating JIT retracing.
pub struct PaddedBatch {
  graph : GraphData
  node_mask : Array[Double]
  edge_mask : Array[Double]
  graph_ids : Array[Int32]
  real_nodes : Int32
  real_edges : Int32
  n_graphs : Int32
}

///|
/// Pad an array of variable-size graphs with a dummy absorbing graph up to fixed `(n_node, n_edge)`.
pub fn pad_graphs(
  graphs : ArrayView[GraphData],
  n_node~ : Int32,
  n_edge~ : Int32,
) -> PaddedBatch raise @jax_spec.Refused {
  if graphs.is_empty() {
    raise @jax_spec.InvalidArgument("pad_graphs requires non-empty graph list")
  }
  let feat_dim = graphs[0].x.shape()[1]
  let mut tot_n = 0
  let mut tot_e = 0
  for g in graphs {
    if g.x.shape()[1] != feat_dim {
      raise @jax_spec.ShapeMismatch(
        "pad_graphs: all graphs must share feature dimension",
      )
    }
    tot_n += g.num_nodes
    tot_e += g.edge_src.length()
  }
  if tot_n > n_node || tot_e > n_edge {
    raise @jax_spec.ShapeMismatch(
      "pad_graphs: batch exceeds fixed static quota",
    )
  }
  let src = Array::make(n_edge, n_node - 1)
  let dst = Array::make(n_edge, n_node - 1)
  let feats = Array::make(n_node * feat_dim, 0.0)
  let node_mask = Array::make(n_node, 0.0)
  let edge_mask = Array::make(n_edge, 0.0)
  let graph_ids = Array::make(n_node, graphs.length())
  let mut n_off = 0
  let mut e_off = 0
  for gi = 0; gi < graphs.length(); gi = gi + 1 {
    let g = graphs[gi]
    let xf = g.x.to_doubles()
    for i = 0; i < g.num_nodes; i = i + 1 {
      node_mask[n_off + i] = 1.0
      graph_ids[n_off + i] = gi
      for f = 0; f < feat_dim; f = f + 1 {
        feats[(n_off + i) * feat_dim + f] = xf[i * feat_dim + f]
      }
    }
    for e = 0; e < g.edge_src.length(); e = e + 1 {
      src[e_off + e] = g.edge_src[e] + n_off
      dst[e_off + e] = g.edge_dst[e] + n_off
      edge_mask[e_off + e] = 1.0
    }
    n_off += g.num_nodes
    e_off += g.edge_src.length()
  }
  let x_t = @jax_spec.Tensor::from_array(feats, shape=[n_node, feat_dim])
  {
    graph: GraphData::new(n_node, src, dst, x_t),
    node_mask,
    edge_mask,
    graph_ids,
    real_nodes: tot_n,
    real_edges: tot_e,
    n_graphs: graphs.length(),
  }
}

///|
/// Strip padded dummy nodes returning only predictions for real nodes `[0, real_nodes)`.
pub fn unpad_preds(
  batch : PaddedBatch,
  preds : ArrayView[Double],
) -> Array[Double] {
  Array::makei(batch.real_nodes, i => preds[i])
}

///|
/// Deterministic Stochastic Block Model synthetic graph generator (`sbm_graph`).
/// Set `p_in < p_out` to construct heterophilic graphs.
pub fn sbm_graph(
  nodes_per_block : Int32,
  n_blocks~ : Int32 = 2,
  feat_dim~ : Int32 = 4,
  p_in~ : Double = 1.0,
  p_out~ : Double = 0.0,
  seed~ : UInt64 = 42UL,
) -> (GraphData, Array[Int32]) raise @jax_spec.Refused {
  let n = nodes_per_block * n_blocks
  let src : Array[Int32] = []
  let dst : Array[Int32] = []
  let labels = Array::makei(n, i => i / nodes_per_block)
  let mut st = seed ^ 0x9E3779B97F4A7C15UL
  fn next_u01() -> Double {
    st = (st ^ (st >> 12)) * 0xBF58476D1CE4E5B9UL
    st = (st ^ (st >> 25)) * 0x94D049BB133111EBUL
    st = st ^ (st >> 27)
    (st & 0xFFFFFFUL).to_double() / 16777216.0
  }
  for i = 0; i < n; i = i + 1 {
    for j = i + 1; j < n; j = j + 1 {
      let prob = if labels[i] == labels[j] { p_in } else { p_out }
      if next_u01() < prob {
        src.push(i)
        dst.push(j)
        src.push(j)
        dst.push(i)
      }
    }
  }
  // Ensure adjacent blocks remain connected when p_out is zero.
  if p_out <= 0.0 {
    for b = 0; b + 1 < n_blocks; b = b + 1 {
      let u = b * nodes_per_block
      let v = (b + 1) * nodes_per_block
      src.push(u)
      dst.push(v)
      src.push(v)
      dst.push(u)
    }
  }
  let feats = Array::makei(n * feat_dim, idx => {
    let node = idx / feat_dim
    let f = idx % feat_dim
    if f == labels[node] % feat_dim {
      1.0
    } else {
      0.0
    }
  })
  let x = @jax_spec.Tensor::from_array(feats, shape=[n, feat_dim])
  (GraphData::new(n, src, dst, x), labels)
}

///|
/// Synthetic BA-like base graph attached to a 5-node house motif for explainer benchmarks.
pub fn ba_house_motif() -> (GraphData, Array[Int32]) raise @jax_spec.Refused {
  // Nodes 0..3 base chain; nodes 4..8 house motif (square 4-5-6-7 + roof 8 connected to 6,7).
  let pairs = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (6, 8),
    (7, 8),
  ]
  let src : Array[Int32] = []
  let dst : Array[Int32] = []
  for p in pairs {
    src.push(p.0)
    dst.push(p.1)
    src.push(p.1)
    dst.push(p.0)
  }
  let x = @jax_spec.Tensor::ones([9, 2])
  (GraphData::new(9, src, dst, x), [0, 0, 0, 0, 1, 1, 1, 1, 1])
}

///|
/// Pair of non-isomorphic 2-regular 6-node graphs (`C6` vs `C3 U C3`) indistinguishable by 1-WL.
pub fn wl_hard_pair() -> (GraphData, GraphData) raise @jax_spec.Refused {
  let c6_s : Array[Int32] = [0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0]
  let c6_d : Array[Int32] = [1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 4, 5]
  let tri_s : Array[Int32] = [0, 1, 2, 1, 2, 0, 3, 4, 5, 4, 5, 3]
  let tri_d : Array[Int32] = [1, 2, 0, 0, 1, 2, 4, 5, 3, 3, 4, 5]
  let x = @jax_spec.Tensor::ones([6, 2])
  (GraphData::new(6, c6_s, c6_d, x), GraphData::new(6, tri_s, tri_d, x))
}
