///|
/// Gradient-based edge-importance explainer minimizing prediction drift + mask size penalty.
pub struct GnnExplainer {
  steps : Int32
  lr : Double
  size_reg : Double
}

///|
pub fn GnnExplainer::new(
  steps~ : Int32 = 20,
  lr~ : Double = 0.2,
  size_reg~ : Double = 0.01,
) -> GnnExplainer {
  { steps, lr, size_reg, }
}

///|
pub fn GnnExplainer::explain_edges(
  self : GnnExplainer,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
  w : @jax_spec.Tensor,
) -> Array[Double] raise @jax_spec.Refused {
  let e = g.edge_src.length()
  let target = @mp.MessagePassing::propagate(
    GcnConv::from_weight(w, add_self_loops=false),
    g,
    x,
  )
  let msgs = gather_src_features(x, g.edge_src).matmul(w)
  let mut mask = @jax_spec.Tensor::zeros([e, 1])
  for _s = 0; _s < self.steps; _s = _s + 1 {
    let grad_m = @moonjax.grad(
      m => {
        let gate = m.sigmoid()
        let pred = @mp.scatter_add(
          msgs * gate.broadcast_to(msgs.shape()),
          g.edge_dst,
          g.num_nodes,
        )
        let diff = pred - target
        (diff * diff).sum() +
        gate.sum() * @jax_spec.Tensor::scalar(self.size_reg)
      },
      mask,
    )
    mask = mask - grad_m * @jax_spec.Tensor::scalar(self.lr)
  }
  mask.sigmoid().to_doubles()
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

///|
/// Inductive parameterized graph explainer (`PGExplainer`) scoring any unseen graph's
/// edges in `O(E)` via a shared linear head over concatenated endpoint embeddings `[h_u || h_v]`.
pub struct PgExplainer {
  scorer : @dl_nn.Linear
  temperature : Double
}

///|
pub fn PgExplainer::new(
  emb_dim : Int32,
  temperature~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> PgExplainer raise @jax_spec.Refused {
  {
    scorer: @dl_nn.Linear::new(2 * emb_dim, 1, seed~),
    temperature: if temperature > 1.0e-4 {
      temperature
    } else {
      1.0
    },
  }
}

///|
pub fn PgExplainer::explain(
  self : PgExplainer,
  g : @data.GraphData,
  node_emb : @jax_spec.Tensor,
) -> Array[Double] raise @jax_spec.Refused {
  let e = g.edge_src.length()
  if e == 0 {
    return []
  }
  let d = node_emb.shape()[1].to_int()
  let ev = node_emb.to_doubles()
  let cat : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    for j = 0; j < d; j = j + 1 {
      cat.push(ev[u * d + j])
    }
    for j = 0; j < d; j = j + 1 {
      cat.push(ev[v * d + j])
    }
  }
  let logits = @dl_mod.Module::forward(
    self.scorer,
    @jax_spec.Tensor::from_array(cat, shape=[e, 2 * d]),
  ).to_doubles()
  Array::makei(e, i => 1.0 / (1.0 + @math.exp(-logits[i] / self.temperature)))
}
