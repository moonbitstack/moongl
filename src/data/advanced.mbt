///|
pub fn HeteroGraphData::add_node_type(
  self : HeteroGraphData,
  node_type : String,
  x : @jax_spec.Tensor,
) -> Unit {
  self.node_feats[node_type] = x
}

///|
pub fn HeteroGraphData::add_edge_type(
  self : HeteroGraphData,
  src_type : String,
  rel_type : String,
  dst_type : String,
  src_idx : Array[Int32],
  dst_idx : Array[Int32],
) -> Unit raise @jax_spec.Refused {
  if src_idx.length() != dst_idx.length() {
    raise @jax_spec.ShapeMismatch("hetero edge src/dst length mismatch")
  }
  self.edge_types["\{src_type}:\{rel_type}:\{dst_type}"] = (
    src_idx.copy(),
    dst_idx.copy(),
  )
}

///|
pub fn HeteroGraphData::node_types(self : HeteroGraphData) -> Array[String] {
  let out : Array[String] = []
  for kv in self.node_feats {
    out.push(kv.0)
  }
  out.sort()
  out
}

///|
pub fn HeteroGraphData::edge_type_names(
  self : HeteroGraphData,
) -> Array[String] {
  let out : Array[String] = []
  for kv in self.edge_types {
    out.push(kv.0)
  }
  out.sort()
  out
}

///|
/// Higher-order hypergraph storing node-to-hyperedge incidence pairs.
pub struct HypergraphData {
  num_nodes : Int32
  num_hyperedges : Int32
  incidence_node : Array[Int32]
  incidence_edge : Array[Int32]
  x : @jax_spec.Tensor
}

///|
pub fn HypergraphData::new(
  num_nodes : Int32,
  num_hyperedges : Int32,
  incidence_node : Array[Int32],
  incidence_edge : Array[Int32],
  x : @jax_spec.Tensor,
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
  {
    num_nodes,
    num_hyperedges,
    incidence_node: incidence_node.copy(),
    incidence_edge: incidence_edge.copy(),
    x,
  }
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

///|
/// 3D geometric graph with scalar node features `x` (`[N, F]`) and 3D coordinates `pos` (`[N, 3]`).
pub struct GeomGraph {
  num_nodes : Int32
  edge_src : Array[Int32]
  edge_dst : Array[Int32]
  x : @jax_spec.Tensor
  pos : @jax_spec.Tensor
}

///|
pub fn GeomGraph::new(
  num_nodes : Int32,
  edge_src : Array[Int32],
  edge_dst : Array[Int32],
  x : @jax_spec.Tensor,
  pos : @jax_spec.Tensor,
) -> GeomGraph raise @jax_spec.Refused {
  if edge_src.length() != edge_dst.length() {
    raise @jax_spec.ShapeMismatch("geom graph edge src/dst mismatch")
  }
  let psh = pos.shape()
  if psh.length() != 2 || psh[0] != num_nodes || psh[1] != 3 {
    raise @jax_spec.ShapeMismatch("geom graph pos must have shape [N, 3]")
  }
  { num_nodes, edge_src: edge_src.copy(), edge_dst: edge_dst.copy(), x, pos, }
}

///|
/// Displacement vectors `pos[dst] - pos[src]` of shape `[E, 3]`.
pub fn GeomGraph::edge_vectors(
  self : GeomGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pv = self.pos.to_doubles()
  let e = self.edge_src.length()
  let out : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = self.edge_src[k].to_int()
    let v = self.edge_dst[k].to_int()
    for d = 0; d < 3; d = d + 1 {
      out.push(pv[v * 3 + d] - pv[u * 3 + d])
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[e, 3])
}

///|
/// Euclidean distances `||pos[dst] - pos[src]||` of shape `[E, 1]`.
pub fn GeomGraph::edge_distances(
  self : GeomGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pv = self.pos.to_doubles()
  let e = self.edge_src.length()
  let out : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = self.edge_src[k].to_int()
    let v = self.edge_dst[k].to_int()
    let mut ss = 0.0
    for d = 0; d < 3; d = d + 1 {
      let diff = pv[v * 3 + d] - pv[u * 3 + d]
      ss = ss + diff * diff
    }
    out.push(ss.sqrt())
  }
  @jax_spec.Tensor::from_array(out, shape=[e, 1])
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

///|
fn dataframe_numeric_tensor(
  df : @col.DataFrame,
  exclude_cols : Array[String],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let num_cols : Array[@col.Series] = []
  for s in df.columns() {
    if exclude_cols.contains(s.name()) {
      continue
    }
    let mut is_num = false
    for r = 0; r < s.len(); r = r + 1 {
      if s.get(r).as_f64() is Some(_) {
        is_num = true
        break
      }
    }
    if is_num {
      num_cols.push(s)
    }
  }
  let n = df.height()
  if num_cols.length() == 0 {
    return @jax_spec.Tensor::ones([if n > 0 { n } else { 1 }, 1])
  }
  let f = num_cols.length()
  let vals : Array[Double] = []
  for r = 0; r < n; r = r + 1 {
    for c = 0; c < f; c = c + 1 {
      vals.push(num_cols[c].get(r).as_f64().unwrap_or(0.0))
    }
  }
  @jax_spec.Tensor::from_array(vals, shape=[n, f])
}

///|
/// Construct a `HeteroGraphData` directly from a `@moondata/dataset.RelationalDataset`,
/// honoring `cutoff_time` temporal leakage guards via `rel.as_of(...)`.
pub fn from_relational(
  rel : @dataset.RelationalDataset,
  cutoff_time? : Int64,
) -> HeteroGraphData raise @jax_spec.Refused {
  let hg = HeteroGraphData::new()
  let frames : Map[String, @col.DataFrame] = Map([])
  // Determine which tables have a time_col on any incident relation edge
  let time_cols : Map[String, String] = Map([])
  for e in rel.relations() {
    match e.time_col {
      Some(tc) => time_cols[e.child_table] = tc
      None => ()
    }
  }
  for name in rel.table_names() {
    let df = match (cutoff_time, time_cols.get(name)) {
      (Some(cut), Some(tc)) =>
        rel.as_of(name, cut, time_col=tc) catch {
          err => raise @jax_spec.InvalidArgument(err.message())
        }
      _ =>
        rel.table(name) catch {
          err => raise @jax_spec.InvalidArgument(err.message())
        }
    }
    frames[name] = df
    let excl : Array[String] = []
    match time_cols.get(name) {
      Some(tc) => excl.push(tc)
      None => ()
    }
    hg.add_node_type(name, dataframe_numeric_tensor(df, excl))
  }
  for e in rel.relations() {
    let pdf = frames[e.parent_table]
    let cdf = frames[e.child_table]
    let p_key = pdf.column(e.parent_key) catch {
      err => raise @jax_spec.InvalidArgument(err.message())
    }
    let c_key = cdf.column(e.child_key) catch {
      err => raise @jax_spec.InvalidArgument(err.message())
    }
    let p_map : Map[String, Int32] = Map([])
    for r = 0; r < pdf.height(); r = r + 1 {
      p_map[p_key.get(r).to_display()] = r
    }
    let src_idx : Array[Int32] = []
    let dst_idx : Array[Int32] = []
    for r = 0; r < cdf.height(); r = r + 1 {
      match p_map.get(c_key.get(r).to_display()) {
        Some(pr) => {
          src_idx.push(r)
          dst_idx.push(pr)
        }
        None => ()
      }
    }
    hg.add_edge_type(
      e.child_table,
      "\{e.child_key}_to_\{e.parent_key}",
      e.parent_table,
      src_idx,
      dst_idx,
    )
  }
  hg
}

///|
/// Random-walk structural encoding (`RWSE`): diagonal of `P^1, P^2, ..., P^steps`.
pub fn random_walk_se(
  g : GraphData,
  steps~ : Int32 = 4,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let adj = Array::make(n * n, 0.0)
  for k = 0; k < g.edge_src.length(); k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      adj[u * n + v] = adj[u * n + v] + 1.0
    }
  }
  let p = Array::make(n * n, 0.0)
  for u = 0; u < n; u = u + 1 {
    let mut deg = 0.0
    for v = 0; v < n; v = v + 1 {
      deg = deg + adj[u * n + v]
    }
    if deg > 0.0 {
      for v = 0; v < n; v = v + 1 {
        p[u * n + v] = adj[u * n + v] / deg
      }
    }
  }
  let out = Array::make(n * steps.to_int(), 0.0)
  let mut cur = p.copy()
  for s = 0; s < steps.to_int(); s = s + 1 {
    for i = 0; i < n; i = i + 1 {
      out[i * steps.to_int() + s] = cur[i * n + i]
    }
    if s < steps.to_int() - 1 {
      let next = Array::make(n * n, 0.0)
      for i = 0; i < n; i = i + 1 {
        for k = 0; k < n; k = k + 1 {
          let pik = cur[i * n + k]
          if pik != 0.0 {
            for j = 0; j < n; j = j + 1 {
              next[i * n + j] = next[i * n + j] + pik * p[k * n + j]
            }
          }
        }
      }
      cur = next
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[g.num_nodes, steps])
}

///|
/// Symmetric normalized Laplacian positional encoding (`LapPE`) using Jacobi eigendecomposition.
pub fn laplacian_pe(
  g : GraphData,
  k~ : Int32 = 2,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let norm_a = g.symmetric_norm_adj().to_doubles()
  let lap = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      lap[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - norm_a[i * n + j]
    }
  }
  let vecs = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    vecs[i * n + i] = 1.0
  }
  for _sweep = 0; _sweep < 30; _sweep = _sweep + 1 {
    for p = 0; p < n; p = p + 1 {
      for q = p + 1; q < n; q = q + 1 {
        let apq = lap[p * n + q]
        if apq.abs() < 1.0e-12 {
          continue
        }
        let app = lap[p * n + p]
        let aqq = lap[q * n + q]
        let tau = (aqq - app) / (2.0 * apq)
        let t = if tau >= 0.0 {
          1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
          -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        }
        let c = 1.0 / (1.0 + t * t).sqrt()
        let s = t * c
        for i = 0; i < n; i = i + 1 {
          let aip = lap[i * n + p]
          let aiq = lap[i * n + q]
          lap[i * n + p] = c * aip - s * aiq
          lap[i * n + q] = s * aip + c * aiq
        }
        for j = 0; j < n; j = j + 1 {
          let apj = lap[p * n + j]
          let aqj = lap[q * n + j]
          lap[p * n + j] = c * apj - s * aqj
          lap[q * n + j] = s * apj + c * aqj
        }
        for i = 0; i < n; i = i + 1 {
          let vip = vecs[i * n + p]
          let viq = vecs[i * n + q]
          vecs[i * n + p] = c * vip - s * viq
          vecs[i * n + q] = s * vip + c * viq
        }
      }
    }
  }
  let order : Array[(Double, Int32)] = []
  for i = 0; i < n; i = i + 1 {
    order.push((lap[i * n + i], i))
  }
  order.sort_by(fn(a, b) {
    if a.0 < b.0 {
      -1
    } else if a.0 > b.0 {
      1
    } else {
      a.1 - b.1
    }
  })
  let out = Array::make(n * k.to_int(), 0.0)
  for c = 0; c < k.to_int(); c = c + 1 {
    // Skip trivial constant eigenvector if enough modes exist
    let mode_pos = if c + 1 < n { c + 1 } else { c % n }
    let col_idx = order[mode_pos].1.to_int()
    for i = 0; i < n; i = i + 1 {
      out[i * k.to_int() + c] = vecs[i * n + col_idx]
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[g.num_nodes, k])
}

///|
/// Link prediction Mean Reciprocal Rank delegating directly to `@moonstat/metrics.mrr`.
pub fn link_mrr(
  y_true : Array[Array[Double]],
  y_score : Array[Array[Double]],
) -> Double raise @jax_spec.Refused {
  @stat_metrics.mrr(y_true, y_score) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}

///|
/// Link prediction Hits@K delegating directly to `@moonstat/metrics.hits_at_k`.
pub fn link_hits_at_k(
  ranks : ArrayView[Int32],
  k~ : Int32 = 10,
) -> Double raise @jax_spec.Refused {
  @stat_metrics.hits_at_k(ranks, k~) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}
