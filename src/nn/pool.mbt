///|
/// Global sum pooling over a `BatchGraph`.
pub fn global_add_pool(
  x : @jax_spec.Tensor,
  bg : @data.BatchGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @mp.scatter_add(x, bg.batch, bg.num_graphs)
}

///|
/// Global mean pooling over a `BatchGraph`.
pub fn global_mean_pool(
  x : @jax_spec.Tensor,
  bg : @data.BatchGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @mp.scatter_mean(x, bg.batch, bg.num_graphs)
}

///|
/// Global max pooling over a `BatchGraph`.
pub fn global_max_pool(
  x : @jax_spec.Tensor,
  bg : @data.BatchGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @mp.scatter_max_diff(x, bg.batch, bg.num_graphs)
}

///|
/// Result of node-dropping pooling layers (`TopKPool`, `SagPool`).
pub struct PoolResult {
  x : @jax_spec.Tensor
  keep_idx : Array[Int32]
  scores : Array[Double]
}

///|
/// Top-K projection graph pooling retaining the highest-scoring `ceil(ratio * N)` nodes.
pub struct TopKPool {
  ratio : Double
  proj : @jax_spec.Tensor
}

///|
pub fn TopKPool::new(
  in_ch : Int32,
  ratio~ : Double = 0.5,
) -> TopKPool raise @jax_spec.Refused {
  let w = Array::makei(in_ch.to_int(), i => 1.0 / (i + 1).to_double())
  { ratio, proj: @jax_spec.Tensor::from_array(w, shape=[in_ch, 1]), }
}

///|
pub fn TopKPool::forward(
  self : TopKPool,
  x : @jax_spec.Tensor,
) -> PoolResult raise @jax_spec.Refused {
  let n = x.shape()[0].to_int()
  let f = x.shape()[1].to_int()
  let raw_scores = x.matmul(self.proj).to_doubles()
  let ranked : Array[(Double, Int32)] = []
  for i = 0; i < n; i = i + 1 {
    ranked.push((raw_scores[i], i))
  }
  ranked.sort_by(fn(a, b) {
    if a.0 > b.0 {
      -1
    } else if a.0 < b.0 {
      1
    } else {
      a.1 - b.1
    }
  })
  let mut k = (n.to_double() * self.ratio).ceil().to_int()
  if k < 1 {
    k = 1
  }
  if k > n {
    k = n
  }
  let keep : Array[Int32] = []
  for i = 0; i < k; i = i + 1 {
    keep.push(ranked[i].1)
  }
  keep.sort()
  let xv = x.to_doubles()
  let out : Array[Double] = []
  for idx in keep {
    let gate = @math.tanh(raw_scores[idx.to_int()])
    for j = 0; j < f; j = j + 1 {
      out.push(xv[idx.to_int() * f + j] * gate)
    }
  }
  {
    x: @jax_spec.Tensor::from_array(out, shape=[k, f]),
    keep_idx: keep,
    scores: raw_scores,
  }
}

///|
/// Self-Attention Graph Pooling (`SAGPool`) computing node scores via a `GcnConv`.
pub struct SagPool {
  ratio : Double
  score_gcn : GcnConv
}

///|
pub fn SagPool::new(
  in_ch : Int32,
  ratio~ : Double = 0.5,
  seed~ : UInt64 = 42UL,
) -> SagPool raise @jax_spec.Refused {
  { ratio, score_gcn: GcnConv::new(in_ch, 1, bias=false, seed~), }
}

///|
pub fn SagPool::forward(
  self : SagPool,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
) -> PoolResult raise @jax_spec.Refused {
  let scores = @mp.MessagePassing::propagate(self.score_gcn, g, x).to_doubles()
  let n = x.shape()[0].to_int()
  let f = x.shape()[1].to_int()
  let ranked : Array[(Double, Int32)] = []
  for i = 0; i < n; i = i + 1 {
    ranked.push((scores[i], i))
  }
  ranked.sort_by(fn(a, b) {
    if a.0 > b.0 {
      -1
    } else if a.0 < b.0 {
      1
    } else {
      a.1 - b.1
    }
  })
  let mut k = (n.to_double() * self.ratio).ceil().to_int()
  if k < 1 {
    k = 1
  }
  if k > n {
    k = n
  }
  let keep : Array[Int32] = []
  for i = 0; i < k; i = i + 1 {
    keep.push(ranked[i].1)
  }
  keep.sort()
  let xv = x.to_doubles()
  let out : Array[Double] = []
  for idx in keep {
    let gate = @math.tanh(scores[idx.to_int()])
    for j = 0; j < f; j = j + 1 {
      out.push(xv[idx.to_int() * f + j] * gate)
    }
  }
  {
    x: @jax_spec.Tensor::from_array(out, shape=[k, f]),
    keep_idx: keep,
    scores,
  }
}

///|
/// Differentiable soft-cluster pooling (`DiffPool`) mapping `[N, F]` -> `[K, F]` and `[K, K]`.
pub struct DiffPool {
  assign_lin : @dl_nn.Linear
}

///|
pub fn DiffPool::new(
  in_ch : Int32,
  num_clusters : Int32,
  seed~ : UInt64 = 42UL,
) -> DiffPool raise @jax_spec.Refused {
  { assign_lin: @dl_nn.Linear::new(in_ch, num_clusters, seed~), }
}

///|
pub fn DiffPool::forward(
  self : DiffPool,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let s = @dl_nn.softmax(@dl_mod.Module::forward(self.assign_lin, x))
  let st = s.transpose()
  let adj = g.symmetric_norm_adj()
  let next_x = st.matmul(x)
  let next_adj = st.matmul(adj).matmul(s)
  (next_x, next_adj)
}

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
