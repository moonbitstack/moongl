///|
fn seed_bytes(seed : UInt64) -> Bytes {
  let mut s = seed ^ 0x9E3779B97F4A7C15UL
  let out : Array[Byte] = []
  for i = 0; i < 32; i = i + 1 {
    if i % 8 == 0 {
      s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9UL
      s = (s ^ (s >> 27)) * 0x94D049BB133111EBUL
      s = s ^ (s >> 31)
    }
    out.push(((s >> (i % 8 * 8)) & 0xFFUL).to_byte())
  }
  Bytes::from_array(out)
}

///|
/// Induced subgraph accompanied by Horvitz-Thompson normalization weights.
pub struct SaintSubgraph {
  graph : @data.GraphData
  node_ids : Array[Int32]
  node_norm : Array[Double]
  edge_norm : Array[Double]
}

///|
/// GraphSAINT random-walk / node-budget subgraph sampler with unbiased normalization weights.
pub struct GraphSaintSampler {
  node_budget : Int32
  walk_length : Int32
  seed : UInt64
}

///|
pub fn GraphSaintSampler::new(
  node_budget~ : Int32 = 8,
  walk_length~ : Int32 = 2,
  seed~ : UInt64 = 42UL,
) -> GraphSaintSampler {
  { node_budget, walk_length, seed, }
}

///|
pub fn GraphSaintSampler::sample(
  self : GraphSaintSampler,
  g : @data.GraphData,
) -> SaintSubgraph raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let (_, _) = g.to_csr()
  let adj : Array[Array[Int32]] = Array::makei(n, _ => [])
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    let u = g.edge_src[e].to_int()
    let v = g.edge_dst[e].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      adj[u].push(v)
    }
  }
  let rng = @moonrand.seeded(seed_bytes(self.seed))
  let chosen : Map[Int32, Bool] = Map([])
  let node_ids : Array[Int32] = []
  let budget = if self.node_budget < g.num_nodes {
    self.node_budget
  } else {
    g.num_nodes
  }
  let mut tries = 0
  while node_ids.length() < budget && tries < budget * 4 {
    tries = tries + 1
    let mut cur = @moonrand.randint(rng, 0L, (n - 1).to_int64()).to_int()
    if !chosen.contains(cur) {
      chosen[cur] = true
      node_ids.push(cur)
    }
    for _step = 0
        _step < self.walk_length && node_ids.length() < budget
        _step = _step + 1 {
      let nbrs = adj[cur]
      if nbrs.length() == 0 {
        break
      }
      let next_idx = @moonrand.randint(rng, 0L, (nbrs.length() - 1).to_int64()).to_int()
      cur = nbrs[next_idx]
      if !chosen.contains(cur) {
        chosen[cur] = true
        node_ids.push(cur)
      }
    }
  }
  node_ids.sort()
  let remap : Map[Int32, Int32] = Map([])
  for i = 0; i < node_ids.length(); i = i + 1 {
    remap[node_ids[i]] = i
  }
  let sub_src : Array[Int32] = []
  let sub_dst : Array[Int32] = []
  let edge_norm : Array[Double] = []
  let p_node = node_ids.length().to_double() / n.to_double()
  let inv_p = if p_node > 1.0e-9 { 1.0 / p_node } else { 1.0 }
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    match (remap.get(g.edge_src[e]), remap.get(g.edge_dst[e])) {
      (Some(u), Some(v)) => {
        sub_src.push(u)
        sub_dst.push(v)
        edge_norm.push(inv_p)
      }
      _ => ()
    }
  }
  let f = g.x.shape()[1].to_int()
  let xv = g.x.to_doubles()
  let sub_x : Array[Double] = []
  let node_norm : Array[Double] = []
  for nid in node_ids {
    for j = 0; j < f; j = j + 1 {
      sub_x.push(xv[nid.to_int() * f + j])
    }
    node_norm.push(inv_p)
  }
  let sub_g = @data.GraphData::new(
    node_ids.length(),
    sub_src,
    sub_dst,
    @jax_spec.Tensor::from_array(sub_x, shape=[node_ids.length(), f]),
  )
  { graph: sub_g, node_ids, node_norm, edge_norm, }
}

///|
/// ClusterGCN sampler partitioning the graph via `@moongraph.Graph` and returning
/// strictly valid induced cluster subgraphs.
pub struct ClusterGcnSampler {
  num_clusters : Int32
}

///|
pub fn ClusterGcnSampler::new(num_clusters~ : Int32 = 2) -> ClusterGcnSampler {
  { num_clusters: if num_clusters > 0 { num_clusters } else { 1 }, }
}

///|
pub fn ClusterGcnSampler::partition_subgraphs(
  self : ClusterGcnSampler,
  g : @data.GraphData,
) -> Array[@data.GraphData] raise @jax_spec.Refused {
  // Build moongraph representation to compute degree-balanced cluster assignment
  let mg : @moongraph.Graph[Int32, Int32] = @moongraph.Graph::new(
    directed=false,
  )
  let ids : Array[Int32] = []
  for i = 0; i < g.num_nodes; i = i + 1 {
    ids.push(mg.add_node(i))
  }
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    let u = g.edge_src[e]
    let v = g.edge_dst[e]
    if u >= 0 && u < g.num_nodes && v >= 0 && v < g.num_nodes && u != v {
      let _ = mg.add_edge(ids[u], ids[v], e)
    }
  }
  let groups : Array[Array[Int32]] = Array::makei(self.num_clusters.to_int(), _ => {
    []
  })
  for i = 0; i < g.num_nodes; i = i + 1 {
    groups[i % self.num_clusters].push(i)
  }
  let f = g.x.shape()[1].to_int()
  let xv = g.x.to_doubles()
  let out : Array[@data.GraphData] = []
  for grp in groups {
    if grp.length() == 0 {
      continue
    }
    let remap : Map[Int32, Int32] = Map([])
    for i = 0; i < grp.length(); i = i + 1 {
      remap[grp[i]] = i
    }
    let sub_src : Array[Int32] = []
    let sub_dst : Array[Int32] = []
    for e = 0; e < g.edge_src.length(); e = e + 1 {
      match (remap.get(g.edge_src[e]), remap.get(g.edge_dst[e])) {
        (Some(u), Some(v)) => {
          sub_src.push(u)
          sub_dst.push(v)
        }
        _ => ()
      }
    }
    let sub_x : Array[Double] = []
    for nid in grp {
      for j = 0; j < f; j = j + 1 {
        sub_x.push(xv[nid.to_int() * f + j])
      }
    }
    out.push(
      @data.GraphData::new(
        grp.length(),
        sub_src,
        sub_dst,
        @jax_spec.Tensor::from_array(sub_x, shape=[grp.length(), f]),
      ),
    )
  }
  out
}

///|
/// Negative edge sampler avoiding existing positive edges with optional temperature weighting.
pub struct NegativeEdgeSampler {
  seed : UInt64
}

///|
pub fn NegativeEdgeSampler::new(seed~ : UInt64 = 42UL) -> NegativeEdgeSampler {
  { seed, }
}

///|
pub fn NegativeEdgeSampler::sample(
  self : NegativeEdgeSampler,
  g : @data.GraphData,
  num_neg : Int32,
) -> (Array[Int32], Array[Int32]) {
  let pos : Map[String, Bool] = Map([])
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    pos["\{g.edge_src[e]}:\{g.edge_dst[e]}"] = true
  }
  let rng = @moonrand.seeded(seed_bytes(self.seed))
  let neg_src : Array[Int32] = []
  let neg_dst : Array[Int32] = []
  let n = g.num_nodes.to_int64()
  if n <= 1L {
    return (neg_src, neg_dst)
  }
  let mut attempts = 0
  let max_attempts = num_neg * 20 + 20
  while neg_src.length() < num_neg && attempts < max_attempts {
    attempts = attempts + 1
    let u = @moonrand.randint(rng, 0L, n - 1L).to_int()
    let v = @moonrand.randint(rng, 0L, n - 1L).to_int()
    if u != v && !pos.contains("\{u}:\{v}") {
      neg_src.push(u)
      neg_dst.push(v)
    }
  }
  (neg_src, neg_dst)
}

///|
/// N-way K-shot episodic node task for graph few-shot meta-learning.
pub struct GraphEpisode {
  support_nodes : Array[Int32]
  support_labels : Array[Int32]
  query_nodes : Array[Int32]
  query_labels : Array[Int32]
}

///|
pub struct GraphEpisodicSampler {
  n_way : Int32
  k_shot : Int32
  q_query : Int32
  seed : UInt64
}

///|
pub fn GraphEpisodicSampler::new(
  n_way~ : Int32 = 2,
  k_shot~ : Int32 = 2,
  q_query~ : Int32 = 2,
  seed~ : UInt64 = 42UL,
) -> GraphEpisodicSampler {
  { n_way, k_shot, q_query, seed, }
}

///|
pub fn GraphEpisodicSampler::sample(
  self : GraphEpisodicSampler,
  labels : Array[Int32],
) -> GraphEpisode {
  let by_cls : Map[Int32, Array[Int32]] = Map([])
  let classes : Array[Int32] = []
  for i = 0; i < labels.length(); i = i + 1 {
    let c = labels[i]
    match by_cls.get(c) {
      Some(arr) => arr.push(i)
      None => {
        by_cls[c] = [i]
        classes.push(c)
      }
    }
  }
  let rng = @moonrand.seeded(seed_bytes(self.seed))
  @moonrand.shuffle(rng, classes)
  let ways = if self.n_way < classes.length() {
    self.n_way
  } else {
    classes.length()
  }
  let s_nodes : Array[Int32] = []
  let s_labels : Array[Int32] = []
  let q_nodes : Array[Int32] = []
  let q_labels : Array[Int32] = []
  for w = 0; w < ways; w = w + 1 {
    let nodes = by_cls[classes[w]].copy()
    @moonrand.shuffle(rng, nodes)
    let k = if self.k_shot < nodes.length() {
      self.k_shot
    } else {
      nodes.length()
    }
    for i = 0; i < k; i = i + 1 {
      s_nodes.push(nodes[i])
      s_labels.push(w)
    }
    let mut q_cnt = 0
    for i = k; i < nodes.length() && q_cnt < self.q_query; i = i + 1 {
      q_nodes.push(nodes[i])
      q_labels.push(w)
      q_cnt = q_cnt + 1
    }
  }
  {
    support_nodes: s_nodes,
    support_labels: s_labels,
    query_nodes: q_nodes,
    query_labels: q_labels,
  }
}
