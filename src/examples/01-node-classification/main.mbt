///|
fn main {
  try {
    let x = @jax_spec.Tensor::from_array(
      [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0],
      shape=[4, 2],
    )
    let g = @moongl.GraphData::new(4, [0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2], x)
    let gcn = @moongl.GcnConv::new(2, 2)
    let out = @moongl.MessagePassing::propagate(gcn, g, x)
    let sampler = @moongl.NeighborSampler::new(fanout=2)
    let (s_src, _) = sampler.sample(g, [1, 2])
    println(
      "01-node-classification OK: out_shape=\{out.shape().length()}, sampled=\{s_src.length()}",
    )
  } catch {
    _ => abort("01-node-classification failed")
  }
}
