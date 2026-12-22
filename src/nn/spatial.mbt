///|
/// Adapter exposing any `@mp.MessagePassing` layer bound to a `GraphData` as a
/// `@moondl/module.Module` so it plugs directly into `Sequential` / `MoeContainer`.
pub struct GraphLayer[L] {
  layer : L
  graph : @data.GraphData
  name : String
}

///|
pub fn[L] GraphLayer::new(
  layer : L,
  graph : @data.GraphData,
  name~ : String = "GraphLayer",
) -> GraphLayer[L] {
  { layer, graph, name, }
}

///|
pub impl[L : @mp.MessagePassing] @dl_mod.Module for GraphLayer[L] with fn forward(
  self,
  x,
) {
  @mp.MessagePassing::propagate(self.layer, self.graph, x)
}

///|
pub impl[L : @mp.MessagePassing] @dl_mod.Module for GraphLayer[L] with fn split(
  _self,
  prefix~,
) {
  let _ = prefix
  @dl_mod.StateDict::empty()
}

///|
pub impl[L : @mp.MessagePassing] @dl_mod.Module for GraphLayer[L] with fn merge(
  self,
  _state,
  prefix~,
) {
  let _ = prefix
  self
}

///|
pub impl[L : @mp.MessagePassing] @dl_mod.Module for GraphLayer[L] with fn summary_name(
  self,
) {
  self.name
}

///|
fn gather_src_features(
  x : @jax_spec.Tensor,
  edge_src : Array[Int32],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let f = x.shape()[1].to_int()
  let xv = x.to_doubles()
  let out : Array[Double] = []
  for u in edge_src {
    let base = u.to_int() * f
    for j = 0; j < f; j = j + 1 {
      out.push(xv[base + j])
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[edge_src.length(), f])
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
  let n = g.num_nodes
  let norm_a = g.symmetric_norm_adj()
  let eye = Array::make(n.to_int() * n.to_int(), 0.0)
  for i = 0; i < n.to_int(); i = i + 1 {
    eye[i * n.to_int() + i] = 1.0
  }
  let lap_scaled = @jax_spec.Tensor::from_array(eye, shape=[n, n]) -
    norm_a -
    @jax_spec.Tensor::from_array(eye, shape=[n, n])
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
/// GATv2 dynamic graph attention layer using differentiable `@mp.scatter_softmax`.
pub struct GatV2Conv {
  lin_src : @dl_nn.Linear
  lin_dst : @dl_nn.Linear
  attn : @jax_spec.Tensor
  negative_slope : Double
}

///|
pub fn GatV2Conv::new(
  in_ch : Int32,
  out_ch : Int32,
  negative_slope~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> GatV2Conv raise @jax_spec.Refused {
  let vals = Array::makei(out_ch.to_int(), i => {
    0.1 * ((i % 3).to_double() - 1.0)
  })
  {
    lin_src: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed~),
    lin_dst: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed=seed + 1UL),
    attn: @jax_spec.Tensor::from_array(vals, shape=[out_ch, 1]),
    negative_slope,
  }
}

///|
pub impl @mp.MessagePassing for GatV2Conv with fn propagate(self, g, x) {
  let g2 = g.with_self_loops()
  let hs = @dl_mod.Module::forward(self.lin_src, x)
  let hd = @dl_mod.Module::forward(self.lin_dst, x)
  let e = g2.edge_src.length()
  let f = hs.shape()[1].to_int()
  let hsv = hs.to_doubles()
  let hdv = hd.to_doubles()
  let av = self.attn.to_doubles()
  let raw_logits : Array[Double] = []
  let src_msgs : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = g2.edge_src[k].to_int()
    let v = g2.edge_dst[k].to_int()
    let mut score = 0.0
    for j = 0; j < f; j = j + 1 {
      let s = hsv[u * f + j] + hdv[v * f + j]
      let lrelu = if s >= 0.0 { s } else { self.negative_slope * s }
      score = score + av[j] * lrelu
      src_msgs.push(hsv[u * f + j])
    }
    raw_logits.push(score)
  }
  let logits_t = @jax_spec.Tensor::from_array(raw_logits, shape=[e, 1])
  let alpha = @mp.scatter_softmax(logits_t, g2.edge_dst, g2.num_nodes)
  let msg_t = @jax_spec.Tensor::from_array(src_msgs, shape=[e, f])
  @mp.scatter_add(msg_t * alpha.broadcast_to([e, f]), g2.edge_dst, g2.num_nodes)
}

///|
/// Edge-featured Graph Isomorphism Network (`GINEConv`).
pub struct GineConv {
  eps : Double
  lin : @dl_nn.Linear
}

///|
pub fn GineConv::new(
  in_ch : Int32,
  out_ch : Int32,
  eps~ : Double = 0.0,
  seed~ : UInt64 = 42UL,
) -> GineConv raise @jax_spec.Refused {
  { eps, lin: @dl_nn.Linear::new(in_ch, out_ch, seed~), }
}

///|
pub fn GineConv::forward_edges(
  self : GineConv,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
  edge_attr : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let msgs = gather_src_features(x, g.edge_src) + edge_attr
  let activated = msgs.relu()
  let agg = @mp.scatter_add(activated, g.edge_dst, g.num_nodes)
  @dl_mod.Module::forward(
    self.lin,
    x * @jax_spec.Tensor::scalar(1.0 + self.eps) + agg,
  )
}

///|
/// Point-cloud / kNN `EdgeConv` applying an MLP to `[h_dst || h_src - h_dst]` with max aggregation.
pub struct EdgeConv {
  lin : @dl_nn.Linear
}

///|
pub fn EdgeConv::new(
  in_ch : Int32,
  out_ch : Int32,
  seed~ : UInt64 = 42UL,
) -> EdgeConv raise @jax_spec.Refused {
  { lin: @dl_nn.Linear::new(2 * in_ch, out_ch, seed~), }
}

///|
pub impl @mp.MessagePassing for EdgeConv with fn propagate(self, g, x) {
  let e = g.edge_src.length()
  let f = x.shape()[1].to_int()
  let xv = x.to_doubles()
  let cat : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    for j = 0; j < f; j = j + 1 {
      cat.push(xv[v * f + j])
    }
    for j = 0; j < f; j = j + 1 {
      cat.push(xv[u * f + j] - xv[v * f + j])
    }
  }
  let edge_in = @jax_spec.Tensor::from_array(cat, shape=[e, 2 * f])
  let edge_h = @dl_mod.Module::forward(self.lin, edge_in)
  @mp.scatter_max_diff(edge_h, g.edge_dst, g.num_nodes)
}

///|
/// Principal Neighbourhood Aggregation convolution (`PNAConv`).
pub struct PnaConv {
  agg : @mp.PnaAggregator
  lin : @dl_nn.Linear
}

///|
pub fn PnaConv::new(
  in_ch : Int32,
  out_ch : Int32,
  avg_deg_log~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> PnaConv raise @jax_spec.Refused {
  {
    agg: @mp.PnaAggregator::new(avg_deg_log~),
    lin: @dl_nn.Linear::new(13 * in_ch, out_ch, seed~),
  }
}

///|
pub impl @mp.MessagePassing for PnaConv with fn propagate(self, g, x) {
  let msgs = gather_src_features(x, g.edge_src)
  let ag = self.agg.aggregate(msgs, g.edge_dst, g.num_nodes)
  let cat = @jax_spec.concat([x, ag], axis=1)
  @dl_mod.Module::forward(self.lin, cat)
}

///|
/// Hypergraph convolution (`D_v^{-1/2} H D_e^{-1} H^T D_v^{-1/2} X W`).
pub struct HypergraphConv {
  lin : @dl_nn.Linear
}

///|
pub fn HypergraphConv::new(
  in_ch : Int32,
  out_ch : Int32,
  seed~ : UInt64 = 42UL,
) -> HypergraphConv raise @jax_spec.Refused {
  { lin: @dl_nn.Linear::new(in_ch, out_ch, seed~), }
}

///|
pub fn HypergraphConv::forward(
  self : HypergraphConv,
  hg : @data.HypergraphData,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = hg.num_nodes.to_int()
  let m = hg.num_hyperedges.to_int()
  let h_mat = Array::make(n * m, 0.0)
  let dv = Array::make(n, 0.0)
  let de = Array::make(m, 0.0)
  for k = 0; k < hg.incidence_node.length(); k = k + 1 {
    let ni = hg.incidence_node[k].to_int()
    let ei = hg.incidence_edge[k].to_int()
    h_mat[ni * m + ei] = 1.0
    dv[ni] = dv[ni] + 1.0
    de[ei] = de[ei] + 1.0
  }
  let dv_inv_sqrt = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    dv_inv_sqrt[i] = if dv[i] > 0.0 { 1.0 / dv[i].sqrt() } else { 0.0 }
  }
  let de_inv = Array::make(m, 0.0)
  for e = 0; e < m; e = e + 1 {
    de_inv[e] = if de[e] > 0.0 { 1.0 / de[e] } else { 0.0 }
  }
  // XW -> D_v^{-1/2} XW -> H^T -> D_e^{-1} -> H -> D_v^{-1/2}
  let xw = @dl_mod.Module::forward(self.lin, hg.x)
  let f = xw.shape()[1].to_int()
  let xwv = xw.to_doubles()
  let e_buf = Array::make(m * f, 0.0)
  for i = 0; i < n; i = i + 1 {
    for e = 0; e < m; e = e + 1 {
      let hij = h_mat[i * m + e] * dv_inv_sqrt[i]
      if hij != 0.0 {
        for j = 0; j < f; j = j + 1 {
          e_buf[e * f + j] = e_buf[e * f + j] + hij * xwv[i * f + j]
        }
      }
    }
  }
  for e = 0; e < m; e = e + 1 {
    for j = 0; j < f; j = j + 1 {
      e_buf[e * f + j] = e_buf[e * f + j] * de_inv[e]
    }
  }
  let out = Array::make(n * f, 0.0)
  for i = 0; i < n; i = i + 1 {
    for e = 0; e < m; e = e + 1 {
      let hij = h_mat[i * m + e] * dv_inv_sqrt[i]
      if hij != 0.0 {
        for j = 0; j < f; j = j + 1 {
          out[i * f + j] = out[i * f + j] + hij * e_buf[e * f + j]
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[hg.num_nodes, xw.shape()[1]])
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
