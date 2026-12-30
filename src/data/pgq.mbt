///|
/// Extracts a `GraphData` (dense node feature tensor + directed edge index)
/// from any `&@moonpgq.Graph` property graph, returning `(graph_data, vertex_ids)`.
pub fn from_pgq(
  graph : &@moonpgq.Graph,
  feature_keys : Array[String],
  label? : String,
  edge_labels~ : Array[String] = [],
) -> (GraphData, Array[@moonpgq.Value]) raise @jax_spec.Refused {
  let verts : Array[@moonpgq.Vertex] = []
  let iter = match label {
    Some(lbl) => graph.vertices_with_label(lbl)
    None => graph.vertices()
  }
  iter.each(fn(v) { verts.push(v) })
  let n = verts.length()
  if n == 0 {
    raise @jax_spec.InvalidArgument("from_pgq: no matching vertices")
  }
  let idx_by_id : Map[String, Int32] = Map([])
  let node_ids : Array[@moonpgq.Value] = []
  for i = 0; i < n; i = i + 1 {
    let vid = verts[i].id()
    idx_by_id[vid.to_text()] = i
    node_ids.push(vid)
  }
  let d = feature_keys.length()
  if d == 0 {
    raise @jax_spec.InvalidArgument("from_pgq: feature_keys cannot be empty")
  }
  let feat_data : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let v = verts[i]
    for k in feature_keys {
      let val = match v.property(k) {
        Some(p) =>
          match p.as_double() {
            Some(num) => num
            None => 0.0
          }
        None => 0.0
      }
      feat_data.push(val)
    }
  }
  let src : Array[Int32] = []
  let dst : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    let u_id = node_ids[i]
    graph
    .out_edges(u_id, edge_labels)
    .each(fn(e) {
      match idx_by_id.get(e.in_id().to_text()) {
        Some(dst_idx) => {
          src.push(i)
          dst.push(dst_idx)
        }
        None => ()
      }
    })
  }
  let x = @jax_spec.Tensor::from_array(feat_data, shape=[n, d])
  let gd = GraphData::new(n, src, dst, x)
  (gd, node_ids)
}

///|
/// Extracts a `HeteroGraphData` with multiple node labels and edge relations
/// from any `&@moonpgq.Graph` property graph, returning
/// `(hetero_graph, vertex_ids_by_label)`.
pub fn from_pgq_hetero(
  graph : &@moonpgq.Graph,
  node_features : Map[String, Array[String]],
  edge_labels~ : Array[String] = [],
) -> (HeteroGraphData, Map[String, Array[@moonpgq.Value]]) raise @jax_spec.Refused {
  if node_features.length() == 0 {
    raise @jax_spec.InvalidArgument(
      "from_pgq_hetero: node_features cannot be empty",
    )
  }
  let labels : Array[String] = []
  for kv in node_features {
    labels.push(kv.0)
  }
  labels.sort()
  let hg = HeteroGraphData::new()
  let ids_by_label : Map[String, Array[@moonpgq.Value]] = Map([])
  let vid_info : Map[String, (String, Int32)] = Map([])
  for lbl in labels {
    let feat_keys = node_features[lbl]
    let verts : Array[@moonpgq.Vertex] = []
    graph.vertices_with_label(lbl).each(fn(v) { verts.push(v) })
    let n = verts.length()
    if n == 0 {
      continue
    }
    let ids : Array[@moonpgq.Value] = []
    for i = 0; i < n; i = i + 1 {
      let vid = verts[i].id()
      ids.push(vid)
      vid_info[vid.to_text()] = (lbl, i)
    }
    ids_by_label[lbl] = ids
    let d = feat_keys.length()
    let x = if d == 0 {
      @jax_spec.Tensor::ones([n, 1])
    } else {
      let feat_data : Array[Double] = []
      for i = 0; i < n; i = i + 1 {
        let v = verts[i]
        for k in feat_keys {
          let val = match v.property(k) {
            Some(p) =>
              match p.as_double() {
                Some(num) => num
                None => 0.0
              }
            None => 0.0
          }
          feat_data.push(val)
        }
      }
      @jax_spec.Tensor::from_array(feat_data, shape=[n, d])
    }
    hg.add_node_type(lbl, x)
  }
  let grouped : Map[
    String,
    (String, String, String, Array[Int32], Array[Int32]),
  ] = Map([])
  let filter_edges = edge_labels.length() > 0
  graph
  .edges()
  .each(fn(e) {
    let rel = e.label()
    if filter_edges && !edge_labels.contains(rel) {
      return
    }
    match
      (vid_info.get(e.out_id().to_text()), vid_info.get(e.in_id().to_text())) {
      (Some((sl, si)), Some((dl, di))) => {
        let key = "\{sl}:\{rel}:\{dl}"
        match grouped.get(key) {
          Some(entry) => {
            entry.3.push(si)
            entry.4.push(di)
          }
          None => grouped[key] = (sl, rel, dl, [si], [di])
        }
      }
      _ => ()
    }
  })
  let edge_keys : Array[String] = []
  for kv in grouped {
    edge_keys.push(kv.0)
  }
  edge_keys.sort()
  for k in edge_keys {
    let (sl, rel, dl, srcs, dsts) = grouped[k]
    hg.add_edge_type(sl, rel, dl, srcs, dsts)
  }
  (hg, ids_by_label)
}
