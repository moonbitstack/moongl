///|
/// Heterogeneous multi-type graph container storing node features by type
/// and COO edge lists keyed by `"src_type:rel_type:dst_type"`.
pub struct HeteroGraphData {
  node_feats : Map[String, @jax_spec.Tensor]
  edge_types : Map[String, (Array[Int32], Array[Int32])]
}

///|
pub fn HeteroGraphData::new() -> HeteroGraphData {
  { node_feats: Map([]), edge_types: Map([]), }
}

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
