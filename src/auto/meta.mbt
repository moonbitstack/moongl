///|
/// Prototypical few-shot graph classification logits delegating to `@moondl/auto.proto_logits`.
pub fn proto_gnn_logits(
  query : @jax_spec.Tensor,
  prototypes : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.proto_logits(query, prototypes)
}

///|
/// MAML inner-loop graph adaptation delegating directly to `@moondl/auto.maml_adapt`.
pub fn maml_gnn_adapt(
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  theta : @jax_spec.Tensor,
  inner_lr~ : Double = 0.05,
  steps~ : Int32 = 3,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.maml_adapt(loss_fn, theta, inner_lr~, steps~)
}

///|
/// Reptile outer-loop parameter update delegating directly to `@moondl/auto.reptile_update`.
pub fn reptile_gnn_update(
  theta : @jax_spec.Tensor,
  adapted : @jax_spec.Tensor,
  meta_lr~ : Double = 0.1,
) -> @jax_spec.Tensor {
  @dl_auto.reptile_update(theta, adapted, meta_lr~)
}

///|
/// Extracts the local `hops`-hop induced subgraph centered at `seed`,
/// remapping retained node IDs to `[0, sub_num_nodes)`.
pub fn k_hop_subgraph(
  g : @data.GraphData,
  seed : Int32,
  hops~ : Int32 = 1,
) -> @data.GraphData raise @jax_spec.Refused {
  if seed < 0 || seed >= g.num_nodes {
    raise @jax_spec.InvalidArgument("k_hop_subgraph: seed node out of bounds")
  }
  if hops < 0 {
    raise @jax_spec.InvalidArgument("k_hop_subgraph: hops must be >= 0")
  }
  let n = g.num_nodes.to_int()
  let visited = Array::make(n, false)
  visited[seed.to_int()] = true
  let frontier : Array[Int32] = [seed]
  let adj : Array[Array[Int32]] = Array::makei(n, _ => [])
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    let s = g.edge_src[e].to_int()
    let d = g.edge_dst[e].to_int()
    if s >= 0 && s < n && d >= 0 && d < n {
      adj[s].push(d)
      adj[d].push(s)
    }
  }
  let mut cur = frontier
  for _h = 0; _h < hops; _h = _h + 1 {
    let next : Array[Int32] = []
    for u in cur {
      for v in adj[u.to_int()] {
        if !visited[v.to_int()] {
          visited[v.to_int()] = true
          next.push(v)
        }
      }
    }
    cur = next
    if cur.length() == 0 {
      break
    }
  }
  let id_map = Array::make(n, -1)
  let kept : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    if visited[i] {
      id_map[i] = kept.length()
      kept.push(i)
    }
  }
  let feat_dim = g.x.shape()[1]
  let xf = g.x.to_doubles()
  let sub_x = Array::make(kept.length() * feat_dim, 0.0)
  for ni = 0; ni < kept.length(); ni = ni + 1 {
    let old = kept[ni]
    for f = 0; f < feat_dim; f = f + 1 {
      sub_x[ni * feat_dim + f] = xf[old * feat_dim + f]
    }
  }
  let sub_src : Array[Int32] = []
  let sub_dst : Array[Int32] = []
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    let ns = id_map[g.edge_src[e].to_int()]
    let nd = id_map[g.edge_dst[e].to_int()]
    if ns >= 0 && nd >= 0 {
      sub_src.push(ns)
      sub_dst.push(nd)
    }
  }
  let x_t = @jax_spec.Tensor::from_array(sub_x, shape=[kept.length(), feat_dim])
  @data.GraphData::new(kept.length(), sub_src, sub_dst, x_t)
}

///|
fn embed_subgraph_mean(
  sub : @data.GraphData,
) -> Array[Double] raise @jax_spec.Refused {
  let n = sub.num_nodes.to_int()
  let f = sub.x.shape()[1].to_int()
  let xf = sub.x.to_doubles()
  let out = Array::make(f, 0.0)
  if n == 0 {
    return out
  }
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < f; j = j + 1 {
      out[j] = out[j] + xf[i * f + j]
    }
  }
  let inv = 1.0 / n.to_double()
  for j = 0; j < f; j = j + 1 {
    out[j] = out[j] * inv
  }
  out
}

///|
/// Local `k`-hop induced subgraph prototypical few-shot classifier (`G-Meta`),
/// delegating distance logits directly to `@moondl/auto.proto_logits`.
pub struct ProtoGnn {
  hops : Int32
}

///|
pub fn ProtoGnn::new(hops~ : Int32 = 1) -> ProtoGnn {
  { hops, }
}

///|
/// Computes `[n_ways, feat_dim]` class prototypes from support node subgraphs.
pub fn ProtoGnn::prototypes(
  self : ProtoGnn,
  g : @data.GraphData,
  support_nodes : ArrayView[Int32],
  support_labels : ArrayView[Int32],
  n_ways~ : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if support_nodes.length() != support_labels.length() ||
    support_nodes.length() == 0 {
    raise @jax_spec.ShapeMismatch(
      "ProtoGnn::prototypes: support nodes/labels length mismatch or empty",
    )
  }
  if n_ways <= 0 {
    raise @jax_spec.InvalidArgument("ProtoGnn::prototypes: n_ways must be > 0")
  }
  let f = g.x.shape()[1].to_int()
  let sums = Array::make(n_ways.to_int() * f, 0.0)
  let counts = Array::make(n_ways.to_int(), 0)
  for i = 0; i < support_nodes.length(); i = i + 1 {
    let cls = support_labels[i].to_int()
    if cls < 0 || cls >= n_ways.to_int() {
      raise @jax_spec.InvalidArgument(
        "ProtoGnn::prototypes: label out of range",
      )
    }
    let sub = k_hop_subgraph(g, support_nodes[i], hops=self.hops)
    let emb = embed_subgraph_mean(sub)
    counts[cls] = counts[cls] + 1
    for j = 0; j < f; j = j + 1 {
      sums[cls * f + j] = sums[cls * f + j] + emb[j]
    }
  }
  for c = 0; c < n_ways.to_int(); c = c + 1 {
    if counts[c] > 0 {
      let inv = 1.0 / counts[c].to_double()
      for j = 0; j < f; j = j + 1 {
        sums[c * f + j] = sums[c * f + j] * inv
      }
    }
  }
  @jax_spec.Tensor::from_array(sums, shape=[n_ways, f])
}

///|
/// Embeds query node `hops`-hop subgraphs and scores them against `prototypes`
/// via `@moondl/auto.proto_logits`.
pub fn ProtoGnn::predict_logits(
  self : ProtoGnn,
  g : @data.GraphData,
  query_nodes : ArrayView[Int32],
  prototypes : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if query_nodes.length() == 0 {
    raise @jax_spec.InvalidArgument("ProtoGnn::predict_logits: empty queries")
  }
  let f = g.x.shape()[1].to_int()
  let q_vals : Array[Double] = []
  for node in query_nodes {
    let sub = k_hop_subgraph(g, node, hops=self.hops)
    let emb = embed_subgraph_mean(sub)
    for v in emb {
      q_vals.push(v)
    }
  }
  let q_t = @jax_spec.Tensor::from_array(q_vals, shape=[query_nodes.length(), f])
  @dl_auto.proto_logits(q_t, prototypes)
}

///|
/// First-order / Reptile meta-learner for GNN tasks delegating inner adaptation
/// and outer updates directly to `@moondl/auto.{maml_adapt, reptile_update}`.
pub struct MamlGnn {
  inner_lr : Double
  steps : Int32
  meta_lr : Double
}

///|
pub fn MamlGnn::new(
  inner_lr~ : Double = 0.05,
  steps~ : Int32 = 3,
  meta_lr~ : Double = 0.1,
) -> MamlGnn {
  { inner_lr, steps, meta_lr, }
}

///|
pub fn MamlGnn::adapt(
  self : MamlGnn,
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  theta : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.maml_adapt(loss_fn, theta, inner_lr=self.inner_lr, steps=self.steps)
}

///|
pub fn MamlGnn::meta_step(
  self : MamlGnn,
  theta : @jax_spec.Tensor,
  adapted : @jax_spec.Tensor,
) -> @jax_spec.Tensor {
  @dl_auto.reptile_update(theta, adapted, meta_lr=self.meta_lr)
}
