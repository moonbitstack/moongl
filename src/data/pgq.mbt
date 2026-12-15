///|
/// Extracts a `GraphData` (dense node feature tensor + directed edge index)
/// from any `&@moonpgq.Graph` property graph, returning `(graph_data, vertex_ids)`.
pub fn from_pgq(
  graph : &@moonpgq.Graph,
  feature_keys : Array[String],
  label~ : String? = None,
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
