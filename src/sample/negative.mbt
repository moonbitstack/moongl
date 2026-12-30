///|
/// Negative edge sampler avoiding existing positive edges when `filter_existing=true`.
pub struct NegativeEdgeSampler {
  seed : UInt64
  filter_existing : Bool
}

///|
pub fn NegativeEdgeSampler::new(
  seed~ : UInt64 = 42UL,
  filter_existing~ : Bool = true,
) -> NegativeEdgeSampler {
  { seed, filter_existing, }
}

///|
pub fn NegativeEdgeSampler::sample(
  self : NegativeEdgeSampler,
  g : @data.GraphData,
  num_neg : Int32,
) -> (Array[Int32], Array[Int32]) {
  let pos : Map[String, Bool] = Map([])
  if self.filter_existing {
    for e = 0; e < g.edge_src.length(); e = e + 1 {
      pos["\{g.edge_src[e]}:\{g.edge_dst[e]}"] = true
    }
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
    if u != v && (!self.filter_existing || !pos.contains("\{u}:\{v}")) {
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
