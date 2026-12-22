///|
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
  let rng = @moonrand.seeded(Bytes::make(32, self.seed.to_byte())[:])
  let src_out : Array[Int32] = []
  let dst_out : Array[Int32] = []
  for dst in seeds {
    let d = dst.to_int()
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
