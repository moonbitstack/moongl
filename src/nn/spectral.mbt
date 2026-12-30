///|
/// Graph Convolutional Network layer (`D^{-1/2} A_hat D^{-1/2} X W`).
pub struct GcnConv {
  lin : @dl_nn.Linear
  add_self_loops : Bool
}

///|
pub fn GcnConv::new(
  in_ch : Int32,
  out_ch : Int32,
  bias~ : Bool = false,
  add_self_loops~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> GcnConv raise @jax_spec.Refused {
  { lin: @dl_nn.Linear::new(in_ch, out_ch, bias~, seed~), add_self_loops, }
}

///|
pub fn GcnConv::from_weight(
  w : @jax_spec.Tensor,
  add_self_loops~ : Bool = true,
) -> GcnConv {
  { lin: @dl_nn.Linear::from_weights(w), add_self_loops, }
}

///|
pub impl @mp.MessagePassing for GcnConv with fn propagate(self, g, x) {
  let g2 = if self.add_self_loops { g.with_self_loops() } else { g }
  let norm_adj = g2.symmetric_norm_adj()
  let h = @dl_mod.Module::forward(self.lin, x)
  norm_adj.matmul(h)
}

///|
/// Chebyshev spectral graph convolution of polynomial order `K`.
pub struct ChebConv {
  k : Int32
  lins : Array[@dl_nn.Linear]
}

///|
pub fn ChebConv::new(
  in_ch : Int32,
  out_ch : Int32,
  k~ : Int32 = 3,
  seed~ : UInt64 = 42UL,
) -> ChebConv raise @jax_spec.Refused {
  let kk = if k < 1 { 1 } else { k }
  let lins : Array[@dl_nn.Linear] = []
  for i = 0; i < kk; i = i + 1 {
    lins.push(
      @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed=seed + i.to_uint64()),
    )
  }
  { k: kk, lins, }
}

///|
pub impl @mp.MessagePassing for ChebConv with fn propagate(self, g, x) {
  let norm_a = g.symmetric_norm_adj()
  let lap_scaled = norm_a * @jax_spec.Tensor::scalar(-1.0)
  let mut t0 = x
  let mut out = @dl_mod.Module::forward(self.lins[0], t0)
  if self.k >= 2 {
    let t1 = lap_scaled.matmul(x)
    out = out + @dl_mod.Module::forward(self.lins[1], t1)
    let mut prev2 = t0
    let mut prev1 = t1
    for i = 2; i < self.k; i = i + 1 {
      let tk = lap_scaled.matmul(prev1) * @jax_spec.Tensor::scalar(2.0) - prev2
      out = out + @dl_mod.Module::forward(self.lins[i], tk)
      prev2 = prev1
      prev1 = tk
    }
    t0 = prev1
  }
  let _ = t0
  out
}

///|
/// Simplified Graph Convolution (`S^K X W`).
pub struct SgcConv {
  k : Int32
  lin : @dl_nn.Linear
}

///|
pub fn SgcConv::new(
  in_ch : Int32,
  out_ch : Int32,
  k~ : Int32 = 2,
  seed~ : UInt64 = 42UL,
) -> SgcConv raise @jax_spec.Refused {
  {
    k: if k < 1 {
      1
    } else {
      k
    },
    lin: @dl_nn.Linear::new(in_ch, out_ch, seed~),
  }
}

///|
pub impl @mp.MessagePassing for SgcConv with fn propagate(self, g, x) {
  let s = g.with_self_loops().symmetric_norm_adj()
  let mut h = x
  for _i = 0; _i < self.k; _i = _i + 1 {
    h = s.matmul(h)
  }
  @dl_mod.Module::forward(self.lin, h)
}

///|
/// APPNP personalized PageRank teleportation propagation.
pub struct AppnpConv {
  k : Int32
  alpha : Double
}

///|
pub fn AppnpConv::new(k~ : Int32 = 10, alpha~ : Double = 0.1) -> AppnpConv {
  { k, alpha, }
}

///|
pub impl @mp.MessagePassing for AppnpConv with fn propagate(self, g, x) {
  let s = g.with_self_loops().symmetric_norm_adj()
  let mut z = x
  let a = @jax_spec.Tensor::scalar(self.alpha)
  let b = @jax_spec.Tensor::scalar(1.0 - self.alpha)
  for _i = 0; _i < self.k; _i = _i + 1 {
    z = s.matmul(z) * b + x * a
  }
  z
}

///|
/// Deep GCNII layer with initial residual and identity mapping preventing oversmoothing.
pub struct Gcn2Conv {
  alpha : Double
  beta : Double
  lin : @dl_nn.Linear
}

///|
pub fn Gcn2Conv::new(
  dim : Int32,
  alpha~ : Double = 0.1,
  beta~ : Double = 0.5,
  seed~ : UInt64 = 42UL,
) -> Gcn2Conv raise @jax_spec.Refused {
  { alpha, beta, lin: @dl_nn.Linear::new(dim, dim, bias=false, seed~), }
}

///|
pub fn Gcn2Conv::forward_with_h0(
  self : Gcn2Conv,
  g : @data.GraphData,
  h : @jax_spec.Tensor,
  h0 : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let s = g.with_self_loops().symmetric_norm_adj()
  let support = s.matmul(h) * @jax_spec.Tensor::scalar(1.0 - self.alpha) +
    h0 * @jax_spec.Tensor::scalar(self.alpha)
  let transformed = @dl_mod.Module::forward(self.lin, support)
  support * @jax_spec.Tensor::scalar(1.0 - self.beta) +
  transformed * @jax_spec.Tensor::scalar(self.beta)
}

///|
pub impl @mp.MessagePassing for Gcn2Conv with fn propagate(self, g, x) {
  self.forward_with_h0(g, x, x)
}

///|
/// Frequency Adaptive Graph Convolution (`FAGCN`) supporting signed edge attention
/// weights in `(-1, 1)` to adaptively blend low-pass smoothing and high-pass contrast
/// for both homophilic and heterophilic graphs.
pub struct FagcnConv {
  eps : Double
  att_lin : @dl_nn.Linear
}

///|
pub fn FagcnConv::new(
  dim : Int32,
  eps~ : Double = 0.1,
  seed~ : UInt64 = 42UL,
) -> FagcnConv raise @jax_spec.Refused {
  { eps, att_lin: @dl_nn.Linear::new(2 * dim, 1, bias=false, seed~), }
}

///|
pub impl @mp.MessagePassing for FagcnConv with fn propagate(self, g, x) {
  let n = g.num_nodes.to_int()
  let f = x.shape()[1].to_int()
  let e = g.edge_src.length()
  let xv = x.to_doubles()
  let deg = Array::make(n, 0.0)
  for k = 0; k < e; k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      deg[u] = deg[u] + 1.0
      deg[v] = deg[v] + 1.0
    }
  }
  let inv_sqrt = Array::makei(n, i => {
    if deg[i] > 0.0 {
      1.0 / deg[i].sqrt()
    } else {
      0.0
    }
  })
  let pairs : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    for j = 0; j < f; j = j + 1 {
      pairs.push(xv[u * f + j])
    }
    for j = 0; j < f; j = j + 1 {
      pairs.push(xv[v * f + j])
    }
  }
  let raw_att = @dl_mod.Module::forward(
    self.att_lin,
    @jax_spec.Tensor::from_array(pairs, shape=[e, 2 * f]),
  ).to_doubles()
  let msg_vals = Array::make(e * f, 0.0)
  for k = 0; k < e; k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    let coeff = @math.tanh(raw_att[k]) * inv_sqrt[u] * inv_sqrt[v]
    for j = 0; j < f; j = j + 1 {
      msg_vals[k * f + j] = coeff * xv[u * f + j]
    }
  }
  let msgs = @jax_spec.Tensor::from_array(msg_vals, shape=[e, f])
  let agg = @mp.scatter_add(msgs, g.edge_dst, g.num_nodes)
  x * @jax_spec.Tensor::scalar(self.eps) + agg
}

///|
/// MixHop higher-order graph convolution concatenating `P^0 X W_0, P^1 X W_1, ..., P^{K-1} X W_{K-1}`.
pub struct MixHopConv {
  powers : Array[Int32]
  lins : Array[@dl_nn.Linear]
}

///|
pub fn MixHopConv::new(
  in_ch : Int32,
  out_ch_per_power : Int32,
  powers~ : Array[Int32] = [0, 1, 2],
  seed~ : UInt64 = 42UL,
) -> MixHopConv raise @jax_spec.Refused {
  let lins : Array[@dl_nn.Linear] = []
  for i = 0; i < powers.length(); i = i + 1 {
    lins.push(
      @dl_nn.Linear::new(
        in_ch,
        out_ch_per_power,
        bias=false,
        seed=seed + i.to_uint64(),
      ),
    )
  }
  { powers: powers.copy(), lins, }
}

///|
pub impl @mp.MessagePassing for MixHopConv with fn propagate(self, g, x) {
  let s = g.with_self_loops().symmetric_norm_adj()
  let outs : Array[@jax_spec.Tensor] = []
  for i = 0; i < self.powers.length(); i = i + 1 {
    let p = self.powers[i]
    let mut h = x
    for _step = 0; _step < p; _step = _step + 1 {
      h = s.matmul(h)
    }
    outs.push(@dl_mod.Module::forward(self.lins[i], h))
  }
  @jax_spec.concat(outs, axis=1)
}

///|
/// Normalized Dirichlet energy `sum_{(u,v) in E} ||x_u - x_v||^2 / (2 * N)` measuring oversmoothing.
pub fn dirichlet_energy(
  g : @data.GraphData,
  x : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  if n == 0 {
    return 0.0
  }
  let f = x.shape()[1].to_int()
  let xv = x.to_doubles()
  let mut acc = 0.0
  for k = 0; k < g.edge_src.length(); k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      for j = 0; j < f; j = j + 1 {
        let d = xv[u * f + j] - xv[v * f + j]
        acc = acc + d * d
      }
    }
  }
  acc / (2.0 * n.to_double())
}
