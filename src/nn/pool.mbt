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
pub(all) enum JkMode {
  Concat
  Max
  Mean
}

///|
/// Jumping Knowledge multi-layer representation aggregator.
pub struct JumpingKnowledge {
  mode : JkMode
}

///|
pub fn JumpingKnowledge::new(mode~ : JkMode = Concat) -> JumpingKnowledge {
  { mode, }
}

///|
pub fn JumpingKnowledge::aggregate(
  self : JumpingKnowledge,
  layers : Array[@jax_spec.Tensor],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if layers.length() == 0 {
    raise @jax_spec.InvalidArgument("JumpingKnowledge requires >= 1 layer")
  }
  match self.mode {
    Concat => @jax_spec.concat(layers, axis=1)
    Mean => {
      let mut acc = layers[0]
      for i = 1; i < layers.length(); i = i + 1 {
        acc = acc + layers[i]
      }
      acc * @jax_spec.Tensor::scalar(1.0 / layers.length().to_double())
    }
    Max => {
      let sh = layers[0].shape()
      let total = layers[0].to_doubles().length()
      let out = layers[0].to_doubles().copy()
      for i = 1; i < layers.length(); i = i + 1 {
        let lv = layers[i].to_doubles()
        for k = 0; k < total; k = k + 1 {
          if lv[k] > out[k] {
            out[k] = lv[k]
          }
        }
      }
      @jax_spec.Tensor::from_array(out, shape=sh)
    }
  }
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
/// Compute DiffPool auxiliary `(link_recon_loss, entropy_loss)` regularizers.
pub fn DiffPool::aux_loss(
  self : DiffPool,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
) -> (Double, Double) raise @jax_spec.Refused {
  let s = @dl_nn.softmax(@dl_mod.Module::forward(self.assign_lin, x))
  let adj = g.symmetric_norm_adj()
  let recon = s.matmul(s.transpose())
  let diff = adj - recon
  let link_loss = (diff * diff).mean().to_doubles()[0]
  let sv = s.to_doubles()
  let n = s.shape()[0].to_int()
  let k = s.shape()[1].to_int()
  let mut ent = 0.0
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < k; j = j + 1 {
      let p = sv[i * k + j].max(1.0e-12)
      ent = ent - p * @math.ln(p)
    }
  }
  (link_loss, ent / n.to_double())
}
