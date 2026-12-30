///|
/// Homogeneous graph container storing node features `x`, COO edge list `(src, dst)`,
/// and optional edge attributes `edge_attr`.
pub struct GraphData {
  num_nodes : Int32
  edge_src : Array[Int32]
  edge_dst : Array[Int32]
  x : @jax_spec.Tensor
  edge_attr : @jax_spec.Tensor?
}

///|
pub fn GraphData::new(
  num_nodes : Int32,
  edge_src : Array[Int32],
  edge_dst : Array[Int32],
  x : @jax_spec.Tensor,
  edge_attr? : @jax_spec.Tensor,
) -> GraphData raise @jax_spec.Refused {
  if edge_src.length() != edge_dst.length() {
    raise @jax_spec.ShapeMismatch("edge_src and edge_dst length mismatch")
  }
  { num_nodes, edge_src, edge_dst, x, edge_attr, }
}

///|
pub fn GraphData::with_self_loops(self : GraphData) -> GraphData {
  let src = self.edge_src.copy()
  let dst = self.edge_dst.copy()
  for i = 0; i < self.num_nodes.to_int(); i = i + 1 {
    src.push(i)
    dst.push(i)
  }
  {
    num_nodes: self.num_nodes,
    edge_src: src,
    edge_dst: dst,
    x: self.x,
    edge_attr: None,
  }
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
/// Disjoint-union mini-batch graph produced by block-diagonal collation.
pub struct BatchGraph {
  graph : GraphData
  batch : Array[Int32]
  ptr : Array[Int32]
  num_graphs : Int32
}

///|
pub fn BatchGraph::from_graphs(
  graphs : Array[GraphData],
) -> BatchGraph raise @jax_spec.Refused {
  if graphs.length() == 0 {
    raise @jax_spec.InvalidArgument(
      "BatchGraph::from_graphs requires non-empty array",
    )
  }
  let f = graphs[0].x.shape()[1]
  let all_src : Array[Int32] = []
  let all_dst : Array[Int32] = []
  let all_x : Array[Double] = []
  let batch : Array[Int32] = []
  let ptr : Array[Int32] = [0]
  let mut node_off = 0
  for gi = 0; gi < graphs.length(); gi = gi + 1 {
    let g = graphs[gi]
    if g.x.shape()[1] != f {
      raise @jax_spec.ShapeMismatch("BatchGraph feature dim mismatch")
    }
    for k = 0; k < g.edge_src.length(); k = k + 1 {
      all_src.push(g.edge_src[k] + node_off)
      all_dst.push(g.edge_dst[k] + node_off)
    }
    for v in g.x.to_doubles() {
      all_x.push(v)
    }
    for _n = 0; _n < g.num_nodes; _n = _n + 1 {
      batch.push(gi)
    }
    node_off = node_off + g.num_nodes
    ptr.push(node_off)
  }
  let merged_x = @jax_spec.Tensor::from_array(all_x, shape=[node_off, f])
  let merged = GraphData::new(node_off, all_src, all_dst, merged_x)
  { graph: merged, batch, ptr, num_graphs: graphs.length(), }
}

///|
/// Graph dataset adapter exposing `@moondata/dataset.Dataset[GraphData]`.
pub struct GraphDataset {
  graphs : Array[GraphData]
}

///|
pub fn GraphDataset::new(graphs : Array[GraphData]) -> GraphDataset {
  { graphs: graphs.copy(), }
}

///|
pub fn GraphDataset::length(self : GraphDataset) -> Int32 {
  self.graphs.length()
}

///|
pub fn GraphDataset::as_dataset(
  self : GraphDataset,
) -> @dataset.Dataset[GraphData] raise @col.Refused {
  let items = self.graphs
  @dataset.Dataset::new(items.length(), i => items[i])
}

///|
/// Block-diagonal collate function compatible with `@moondata/pipe.DataLoader`.
pub fn batch_graph_collate() -> @pipe.Collate[GraphData, BatchGraph] {
  @pipe.Collate::new(gs => {
    BatchGraph::from_graphs(gs) catch {
      e => raise @col.Broken(Show::to_string(e))
    }
  })
}
