///|
/// Round `count` up to the smallest power-of-two bucket >= `min_quota`,
/// capping static-shape JIT specialization count.
pub fn bucket_quota(count : Int32, min_quota~ : Int32 = 8) -> Int32 {
  let mut q = if min_quota > 1 { min_quota } else { 1 }
  while q < count && q < 1073741824 {
    q = q * 2
  }
  q
}

///|
/// Collate variable-size graphs into a power-of-two bucketed `PaddedBatch`,
/// guaranteeing at most `O(log N)` distinct static shapes under `moonjax.jit`.
pub fn bucketed_pad_collate(
  graphs : ArrayView[@data.GraphData],
  min_node_quota~ : Int32 = 8,
  min_edge_quota~ : Int32 = 16,
) -> @data.PaddedBatch raise @jax_spec.Refused {
  let mut tot_n = 0
  let mut tot_e = 0
  for g in graphs {
    tot_n = tot_n + g.num_nodes
    tot_e = tot_e + g.edge_src.length()
  }
  let n_q = bucket_quota(tot_n, min_quota=min_node_quota)
  let e_q = bucket_quota(tot_e, min_quota=min_edge_quota)
  @data.pad_graphs(graphs, n_node=n_q, n_edge=e_q)
}

///|
/// Streaming mini-batch neighbor loader over a `GraphData` with resumable `cursor`.
pub struct NeighborLoader {
  graph : @data.GraphData
  seeds : Array[Int32]
  fanouts : Array[Int32]
  batch_size : Int32
  mut cursor : Int32
  seed : UInt64
}

///|
pub fn NeighborLoader::new(
  graph : @data.GraphData,
  seeds : Array[Int32],
  fanouts~ : Array[Int32] = [10, 5],
  batch_size~ : Int32 = 16,
  seed~ : UInt64 = 42UL,
) -> NeighborLoader {
  {
    graph,
    seeds: seeds.copy(),
    fanouts: fanouts.copy(),
    batch_size: if batch_size > 0 {
      batch_size
    } else {
      1
    },
    cursor: 0,
    seed,
  }
}

///|
/// Current seed cursor for checkpointing / resuming iteration.
pub fn NeighborLoader::cursor(self : NeighborLoader) -> Int32 {
  self.cursor
}

///|
/// Reset loader iteration back to `cursor = 0` (or a saved checkpoint).
pub fn NeighborLoader::reset(
  self : NeighborLoader,
  cursor~ : Int32 = 0,
) -> Unit {
  self.cursor = if cursor >= 0 { cursor } else { 0 }
}

///|
/// Yield the next induced subgraph batch `(batch_seeds, subgraph)` or `None` when exhausted.
pub fn NeighborLoader::next_batch(
  self : NeighborLoader,
) -> (Array[Int32], @data.GraphData)? raise @jax_spec.Refused {
  if self.cursor >= self.seeds.length() {
    return None
  }
  let end = if self.cursor + self.batch_size < self.seeds.length() {
    self.cursor + self.batch_size
  } else {
    self.seeds.length()
  }
  let batch_seeds : Array[Int32] = []
  for i = self.cursor; i < end; i = i + 1 {
    batch_seeds.push(self.seeds[i])
  }
  self.cursor = end
  let sampler = NeighborSampler::new(seed=self.seed + end.to_uint64())
  let hops = sampler.sample_multihop(self.graph, batch_seeds, self.fanouts)
  let seen : Map[Int32, Int32] = Map([])
  let nodes : Array[Int32] = []
  for s in batch_seeds {
    if !seen.contains(s) {
      seen[s] = nodes.length()
      nodes.push(s)
    }
  }
  let raw_edges : Array[(Int32, Int32)] = []
  for hop in hops {
    let (hs, hd) = hop
    for k = 0; k < hs.length(); k = k + 1 {
      let u = hs[k]
      let v = hd[k]
      if !seen.contains(u) {
        seen[u] = nodes.length()
        nodes.push(u)
      }
      if !seen.contains(v) {
        seen[v] = nodes.length()
        nodes.push(v)
      }
      raw_edges.push((seen[u], seen[v]))
    }
  }
  let f = self.graph.x.shape()[1].to_int()
  let xv = self.graph.x.to_doubles()
  let sub_x : Array[Double] = []
  for nid in nodes {
    let base = nid.to_int() * f
    for j = 0; j < f; j = j + 1 {
      sub_x.push(xv[base + j])
    }
  }
  let sub_src : Array[Int32] = []
  let sub_dst : Array[Int32] = []
  for e in raw_edges {
    sub_src.push(e.0)
    sub_dst.push(e.1)
  }
  let sub_g = @data.GraphData::new(
    nodes.length(),
    sub_src,
    sub_dst,
    @jax_spec.Tensor::from_array(sub_x, shape=[nodes.length(), f]),
  )
  Some((batch_seeds, sub_g))
}
