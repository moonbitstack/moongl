// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Permutation-invariant iterative attention readout (`Set2Set` style) over node matrix `[N, D]`.
pub fn set2set_pool(
  node_feats : @jax_spec.Tensor,
  steps~ : Int32 = 2,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = node_feats.shape()
  if sh.length() != 2 {
    raise @jax_spec.RankMismatch("set2set_pool expects 2D [N, D]")
  }
  let (n, d) = (sh[0], sh[1])
  let mut q = node_feats.mean(axis=0).reshape([1, d])
  let mut r = @jax_spec.Tensor::zeros([1, d])
  for _s = 0; _s < steps; _s = _s + 1 {
    let scores = node_feats.matmul(q.transpose()).reshape([n])
    let sdata = scores.to_doubles()
    let mut mx = sdata[0]
    for v in sdata {
      if v > mx {
        mx = v
      }
    }
    let exps = sdata.map(v => @math.exp(v - mx))
    let mut sum_e = 0.0
    for e in exps {
      sum_e += e
    }
    let w = @jax_spec.Tensor::from_array(exps.map(e => e / sum_e), shape=[1, n])
    r = w.matmul(node_feats)
    q = (q + r) * @jax_spec.Tensor::scalar(0.5)
  }
  @jax_spec.concat([q, r], axis=1)
}

///|
/// Inductive parameterized edge explanation scorer (`PGExplainer` style) mapping `(h_u, h_v)` pairs to edge importance `[0, 1]`.
pub fn pg_explainer_scores(
  g : @data.GraphData,
  node_emb : @jax_spec.Tensor,
) -> Array[Double] raise @jax_spec.Refused {
  let (n, d) = (node_emb.shape()[0], node_emb.shape()[1])
  let data = node_emb.to_doubles()
  Array::makei(g.edge_src.length(), e => {
    let u = g.edge_src[e]
    let v = g.edge_dst[e]
    if u < 0 || u >= n || v < 0 || v >= n {
      0.0
    } else {
      let mut dot = 0.0
      for j = 0; j < d; j = j + 1 {
        dot += data[u * d + j] * data[v * d + j]
      }
      1.0 / (1.0 + @math.exp(-dot))
    }
  })
}
