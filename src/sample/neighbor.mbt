///|
/// Fixed-fanout neighbor sampler supporting both single-hop `sample` and multi-hop `sample_multihop`.
pub struct NeighborSampler {
  fanout : Int32
  seed : UInt64
}

///|
pub fn NeighborSampler::new(
  fanout~ : Int32 = 10,
  seed~ : UInt64 = 42UL,
) -> NeighborSampler {
  { fanout, seed, }
}

///|
pub fn NeighborSampler::sample(
  self : NeighborSampler,
  g : @data.GraphData,
  seeds : Array[Int32],
) -> (Array[Int32], Array[Int32]) {
  let (indptr, indices) = g.to_csr()
  let rng = @moonrand.seeded(seed_bytes(self.seed))
  let src_out : Array[Int32] = []
  let dst_out : Array[Int32] = []
  for dst in seeds {
    let d = dst.to_int()
    if d < 0 || d >= g.num_nodes.to_int() {
      continue
    }
    let st = indptr[d].to_int()
    let en = indptr[d + 1].to_int()
    let deg = en - st
    let take = if deg < self.fanout.to_int() {
      deg
    } else {
      self.fanout.to_int()
    }
    for _k = 0; _k < take; _k = _k + 1 {
      let pick = st +
        @moonrand.randint(rng, 0L, (deg - 1).to_int64()).to_int() % deg
      src_out.push(indices[pick])
      dst_out.push(dst)
    }
  }
  (src_out, dst_out)
}

///|
/// Multi-hop neighbor sampler returning per-hop sampled `(src, dst)` edge lists
/// ordered from the seed frontier outward.
pub fn NeighborSampler::sample_multihop(
  self : NeighborSampler,
  g : @data.GraphData,
  seeds : Array[Int32],
  fanouts : Array[Int32],
) -> Array[(Array[Int32], Array[Int32])] {
  let (indptr, indices) = g.to_csr()
  let rng = @moonrand.seeded(seed_bytes(self.seed))
  let hops : Array[(Array[Int32], Array[Int32])] = []
  let mut frontier = seeds.copy()
  for fo in fanouts {
    let src_out : Array[Int32] = []
    let dst_out : Array[Int32] = []
    let seen : Map[Int32, Bool] = Map([])
    let next_frontier : Array[Int32] = []
    for dst in frontier {
      let d = dst.to_int()
      if d < 0 || d >= g.num_nodes.to_int() {
        continue
      }
      let st = indptr[d].to_int()
      let en = indptr[d + 1].to_int()
      let deg = en - st
      let take = if deg < fo.to_int() { deg } else { fo.to_int() }
      for _k = 0; _k < take; _k = _k + 1 {
        let pick = st +
          @moonrand.randint(rng, 0L, (deg - 1).to_int64()).to_int() % deg
        let u = indices[pick]
        src_out.push(u)
        dst_out.push(dst)
        if !seen.contains(u) {
          seen[u] = true
          next_frontier.push(u)
        }
      }
    }
    hops.push((src_out, dst_out))
    frontier = next_frontier
  }
  hops
}

///|
/// Leak-free link prediction sampler: strips all target supervision edges (both directions)
/// from the message-passing graph so models cannot cheat via direct self-shortcuts.
pub struct LinkSampler {
  undirected : Bool
}

///|
pub fn LinkSampler::new(undirected~ : Bool = true) -> LinkSampler {
  { undirected, }
}

///|
pub fn LinkSampler::strip_targets(
  self : LinkSampler,
  g : @data.GraphData,
  target_src : ArrayView[Int32],
  target_dst : ArrayView[Int32],
) -> @data.GraphData raise @jax_spec.Refused {
  let drop : Map[String, Bool] = Map([])
  let m = if target_src.length() < target_dst.length() {
    target_src.length()
  } else {
    target_dst.length()
  }
  for k = 0; k < m; k = k + 1 {
    let u = target_src[k]
    let v = target_dst[k]
    drop["\{u}:\{v}"] = true
    if self.undirected {
      drop["\{v}:\{u}"] = true
    }
  }
  let keep_src : Array[Int32] = []
  let keep_dst : Array[Int32] = []
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    let u = g.edge_src[e]
    let v = g.edge_dst[e]
    if !drop.contains("\{u}:\{v}") {
      keep_src.push(u)
      keep_dst.push(v)
    }
  }
  @data.GraphData::new(g.num_nodes, keep_src, keep_dst, g.x)
}

///|
/// Causal temporal neighbor sampler strictly retaining historical edges with `ts <= seed_ts`.
pub struct TempSampler {
  fanout : Int32
  seed : UInt64
}

///|
pub fn TempSampler::new(
  fanout~ : Int32 = 10,
  seed~ : UInt64 = 42UL,
) -> TempSampler {
  { fanout, seed, }
}

///|
pub fn TempSampler::sample(
  self : TempSampler,
  tg : @data.TemporalGraph,
  seeds : Array[Int32],
  seed_ts : Int64,
) -> (Array[Int32], Array[Int32], Array[Int64]) {
  let n = tg.num_nodes.to_int()
  let buckets : Array[Array[(Int32, Int64)]] = Array::makei(n, _ => [])
  for e = 0; e < tg.timestamps.length(); e = e + 1 {
    if tg.timestamps[e] <= seed_ts {
      let d = tg.dst[e].to_int()
      if d >= 0 && d < n {
        buckets[d].push((tg.src[e], tg.timestamps[e]))
      }
    }
  }
  let rng = @moonrand.seeded(seed_bytes(self.seed))
  let s_out : Array[Int32] = []
  let d_out : Array[Int32] = []
  let t_out : Array[Int64] = []
  for dst in seeds {
    let d = dst.to_int()
    if d < 0 || d >= n {
      continue
    }
    let cands = buckets[d]
    let deg = cands.length()
    if deg == 0 {
      continue
    }
    let take = if deg < self.fanout.to_int() {
      deg
    } else {
      self.fanout.to_int()
    }
    for _k = 0; _k < take; _k = _k + 1 {
      let pick = @moonrand.randint(rng, 0L, (deg - 1).to_int64()).to_int() % deg
      s_out.push(cands[pick].0)
      d_out.push(dst)
      t_out.push(cands[pick].1)
    }
  }
  (s_out, d_out, t_out)
}

///|
pub fn cluster_gcn_partition(
  g : @data.GraphData,
  num_clusters : Int32,
) -> Array[Array[Int32]] {
  let k = if num_clusters <= 0 { 1 } else { num_clusters.to_int() }
  let parts : Array[Array[Int32]] = Array::makei(k, _ => [])
  for i = 0; i < g.num_nodes.to_int(); i = i + 1 {
    parts[i % k].push(i)
  }
  parts
}
