///|
/// Homogeneous graph container storing node features `x` and COO edge list `(src, dst)`.
pub struct GraphData {
  num_nodes : Int32
  edge_src : Array[Int32]
  edge_dst : Array[Int32]
  x : @jax_spec.Tensor
}

///|
pub fn GraphData::new(
  num_nodes : Int32,
  edge_src : Array[Int32],
  edge_dst : Array[Int32],
  x : @jax_spec.Tensor,
) -> GraphData raise @jax_spec.Refused {
  if edge_src.length() != edge_dst.length() {
    raise @jax_spec.ShapeMismatch("edge_src and edge_dst length mismatch")
  }
  { num_nodes, edge_src, edge_dst, x, }
}

///|
pub fn GraphData::with_self_loops(self : GraphData) -> GraphData {
  let src = self.edge_src.copy()
  let dst = self.edge_dst.copy()
  for i = 0; i < self.num_nodes.to_int(); i = i + 1 {
    src.push(i)
    dst.push(i)
  }
  { num_nodes: self.num_nodes, edge_src: src, edge_dst: dst, x: self.x, }
}

///|
/// Build CSR `(indptr, indices)` grouped by destination node `dst`.
pub fn GraphData::to_csr(self : GraphData) -> (Array[Int32], Array[Int32]) {
  let n = self.num_nodes.to_int()
  let buckets : Array[Array[Int32]] = Array::makei(n, _ => [])
  for e = 0; e < self.edge_dst.length(); e = e + 1 {
    let d = self.edge_dst[e].to_int()
    if d >= 0 && d < n {
      buckets[d].push(self.edge_src[e])
    }
  }
  let indptr : Array[Int32] = [0]
  let indices : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    for u in buckets[i] {
      indices.push(u)
    }
    indptr.push(indices.length())
  }
  (indptr, indices)
}

///|
/// Symmetric normalization `D^{-1/2} A D^{-1/2}` represented as a dense `@jax_spec.Tensor`.
pub fn GraphData::symmetric_norm_adj(
  self : GraphData,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = self.num_nodes.to_int()
  let adj = Array::make(n * n, 0.0)
  for e = 0; e < self.edge_src.length(); e = e + 1 {
    let u = self.edge_src[e].to_int()
    let v = self.edge_dst[e].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      adj[v * n + u] = 1.0
    }
  }
  let deg = Array::make(n, 0.0)
  for v = 0; v < n; v = v + 1 {
    let mut s = 0.0
    for u = 0; u < n; u = u + 1 {
      s = s + adj[v * n + u]
    }
    deg[v] = if s > 0.0 { 1.0 / s.sqrt() } else { 0.0 }
  }
  for v = 0; v < n; v = v + 1 {
    for u = 0; u < n; u = u + 1 {
      adj[v * n + u] = deg[v] * adj[v * n + u] * deg[u]
    }
  }
  @jax_spec.Tensor::from_array(adj, shape=[self.num_nodes, self.num_nodes])
}

///|
pub struct HeteroGraphData {
  node_feats : Map[String, @jax_spec.Tensor]
  edge_types : Map[String, (Array[Int32], Array[Int32])]
}

///|
pub fn HeteroGraphData::new() -> HeteroGraphData {
  { node_feats: Map([]), edge_types: Map([]), }
}
