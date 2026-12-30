///|
/// Higher-order hypergraph storing node-to-hyperedge incidence pairs and optional hyperedge weights.
pub struct HypergraphData {
  num_nodes : Int32
  num_hyperedges : Int32
  incidence_node : Array[Int32]
  incidence_edge : Array[Int32]
  edge_weight : Array[Double]?
  x : @jax_spec.Tensor
}

///|
pub fn HypergraphData::new(
  num_nodes : Int32,
  num_hyperedges : Int32,
  incidence_node : Array[Int32],
  incidence_edge : Array[Int32],
  x : @jax_spec.Tensor,
  edge_weight? : Array[Double],
) -> HypergraphData raise @jax_spec.Refused {
  if incidence_node.length() != incidence_edge.length() {
    raise @jax_spec.ShapeMismatch("hypergraph incidence length mismatch")
  }
  for n in incidence_node {
    if n < 0 || n >= num_nodes {
      raise @jax_spec.InvalidArgument("hypergraph node index out of bounds")
    }
  }
  for e in incidence_edge {
    if e < 0 || e >= num_hyperedges {
      raise @jax_spec.InvalidArgument("hypergraph edge index out of bounds")
    }
  }
  match edge_weight {
    Some(ew) =>
      if ew.length() != num_hyperedges.to_int() {
        raise @jax_spec.ShapeMismatch(
          "hypergraph edge_weight length must equal num_hyperedges",
        )
      }
    None => ()
  }
  {
    num_nodes,
    num_hyperedges,
    incidence_node: incidence_node.copy(),
    incidence_edge: incidence_edge.copy(),
    edge_weight: edge_weight.map(w => w.copy()),
    x,
  }
}

///|
/// Compute the symmetric doubly-normalized incidence operator
/// `D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2}` as a dense `[N, N]` tensor.
pub fn HypergraphData::norm_propagation(
  self : HypergraphData,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = self.num_nodes.to_int()
  let m = self.num_hyperedges.to_int()
  let h_mat = Array::make(n * m, 0.0)
  let ew = match self.edge_weight {
    Some(w) => w
    None => Array::make(m, 1.0)
  }
  let dv = Array::make(n, 0.0)
  let de = Array::make(m, 0.0)
  for k = 0; k < self.incidence_node.length(); k = k + 1 {
    let ni = self.incidence_node[k].to_int()
    let ei = self.incidence_edge[k].to_int()
    h_mat[ni * m + ei] = 1.0
    dv[ni] = dv[ni] + ew[ei]
    de[ei] = de[ei] + 1.0
  }
  let dv_is = Array::makei(n, i => {
    if dv[i] > 0.0 {
      1.0 / dv[i].sqrt()
    } else {
      0.0
    }
  })
  let de_inv = Array::makei(m, e => {
    if de[e] > 0.0 {
      ew[e] / de[e]
    } else {
      0.0
    }
  })
  let prop = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let mut acc = 0.0
      for e = 0; e < m; e = e + 1 {
        let hi = h_mat[i * m + e]
        let hj = h_mat[j * m + e]
        if hi != 0.0 && hj != 0.0 {
          acc = acc + hi * de_inv[e] * hj
        }
      }
      prop[i * n + j] = dv_is[i] * acc * dv_is[j]
    }
  }
  @jax_spec.Tensor::from_array(prop, shape=[self.num_nodes, self.num_nodes])
}

///|
/// Dynamic event-stream graph with per-edge timestamps and optional edge features.
pub struct TemporalGraph {
  num_nodes : Int32
  src : Array[Int32]
  dst : Array[Int32]
  timestamps : Array[Int64]
  edge_feat : @jax_spec.Tensor?
  x : @jax_spec.Tensor
}

///|
pub fn TemporalGraph::new(
  num_nodes : Int32,
  src : Array[Int32],
  dst : Array[Int32],
  timestamps : Array[Int64],
  x : @jax_spec.Tensor,
  edge_feat? : @jax_spec.Tensor,
) -> TemporalGraph raise @jax_spec.Refused {
  if src.length() != dst.length() || src.length() != timestamps.length() {
    raise @jax_spec.ShapeMismatch("temporal graph edge array length mismatch")
  }
  {
    num_nodes,
    src: src.copy(),
    dst: dst.copy(),
    timestamps: timestamps.copy(),
    edge_feat,
    x,
  }
}

///|
/// Return the subgraph containing only events with `timestamp <= cutoff`.
pub fn TemporalGraph::as_of(
  self : TemporalGraph,
  cutoff : Int64,
) -> TemporalGraph raise @jax_spec.Refused {
  let s_out : Array[Int32] = []
  let d_out : Array[Int32] = []
  let t_out : Array[Int64] = []
  let kept_idx : Array[Int32] = []
  for i = 0; i < self.timestamps.length(); i = i + 1 {
    if self.timestamps[i] <= cutoff {
      s_out.push(self.src[i])
      d_out.push(self.dst[i])
      t_out.push(self.timestamps[i])
      kept_idx.push(i)
    }
  }
  let ef_out : @jax_spec.Tensor? = match self.edge_feat {
    Some(ef) => {
      let sh = ef.shape()
      let f = sh[1].to_int()
      let raw = ef.to_doubles()
      let vals : Array[Double] = []
      for k in kept_idx {
        for j = 0; j < f; j = j + 1 {
          vals.push(raw[k * f + j])
        }
      }
      Some(@jax_spec.Tensor::from_array(vals, shape=[kept_idx.length(), sh[1]]))
    }
    None => None
  }
  {
    num_nodes: self.num_nodes,
    src: s_out,
    dst: d_out,
    timestamps: t_out,
    edge_feat: ef_out,
    x: self.x,
  }
}
