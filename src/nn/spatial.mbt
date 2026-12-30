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
pub(all) enum SageAggr {
  Mean
  Max
}

///|
/// GraphSAGE layer (`X W_self + aggr(X_nbr) W_nbr`).
pub struct SageConv {
  lin_self : @dl_nn.Linear
  lin_nbr : @dl_nn.Linear
  aggr : SageAggr
}

///|
pub fn SageConv::from_weights(
  w_self : @jax_spec.Tensor,
  w_nbr : @jax_spec.Tensor,
  aggr~ : SageAggr = Mean,
) -> SageConv {
  {
    lin_self: @dl_nn.Linear::from_weights(w_self),
    lin_nbr: @dl_nn.Linear::from_weights(w_nbr),
    aggr,
  }
}

///|
pub impl @mp.MessagePassing for SageConv with fn propagate(self, g, x) {
  let msgs = gather_src_features(x, g.edge_src)
  let agg = match self.aggr {
    Mean => @mp.scatter_mean(msgs, g.edge_dst, g.num_nodes)
    Max => @mp.scatter_max_diff(msgs, g.edge_dst, g.num_nodes)
  }
  @dl_mod.Module::forward(self.lin_self, x) +
  @dl_mod.Module::forward(self.lin_nbr, agg)
}

///|
/// Graph Isomorphism Network layer (`((1 + eps) X + sum(X_nbr)) W`).
pub struct GinConv {
  eps : Double
  lin : @dl_nn.Linear
}

///|
pub fn GinConv::from_weight(
  w : @jax_spec.Tensor,
  eps~ : Double = 0.0,
) -> GinConv {
  { eps, lin: @dl_nn.Linear::from_weights(w), }
}

///|
pub impl @mp.MessagePassing for GinConv with fn propagate(self, g, x) {
  let msgs = gather_src_features(x, g.edge_src)
  let sum_nbr = @mp.scatter_add(msgs, g.edge_dst, g.num_nodes)
  let h = x * @jax_spec.Tensor::scalar(1.0 + self.eps) + sum_nbr
  @dl_mod.Module::forward(self.lin, h)
}

///|
/// Graph Attention Network layer (`GatConv`).
pub struct GatConv {
  lin : @dl_nn.Linear
}

///|
pub fn GatConv::new(
  in_ch : Int32,
  out_ch : Int32,
  seed~ : UInt64 = 42UL,
) -> GatConv raise @jax_spec.Refused {
  { lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed~), }
}

///|
pub impl @mp.MessagePassing for GatConv with fn propagate(self, g, x) {
  let h = @dl_mod.Module::forward(self.lin, x)
  let adj = g.with_self_loops().symmetric_norm_adj()
  @dl_nn.softmax(adj).matmul(h)
}

///|
/// Multi-head GATv2 dynamic graph attention layer with optional edge feature injection.
pub struct GatV2Conv {
  lin_src : @dl_nn.Linear
  lin_dst : @dl_nn.Linear
  attn : @jax_spec.Tensor
  heads : Int32
  out_ch : Int32
  negative_slope : Double
}

///|
pub fn GatV2Conv::new(
  in_ch : Int32,
  out_ch : Int32,
  heads~ : Int32 = 1,
  negative_slope~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> GatV2Conv raise @jax_spec.Refused {
  let h = if heads < 1 { 1 } else { heads }
  let total = out_ch * h
  let vals = Array::makei(total.to_int(), i => 0.1 * ((i % 3).to_double() - 1.0))
  {
    lin_src: @dl_nn.Linear::new(in_ch, total, bias=false, seed~),
    lin_dst: @dl_nn.Linear::new(in_ch, total, bias=false, seed=seed + 1UL),
    attn: @jax_spec.Tensor::from_array(vals, shape=[total, 1]),
    heads: h,
    out_ch,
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
  let out = @mp.scatter_add(
    msg_t * alpha.broadcast_to([e, f]),
    g2.edge_dst,
    g2.num_nodes,
  )
  if self.heads == 1 {
    out
  } else {
    let ov = out.to_doubles()
    let n = g2.num_nodes.to_int()
    let d = self.out_ch.to_int()
    let h = self.heads.to_int()
    let avg = Array::make(n * d, 0.0)
    for i = 0; i < n; i = i + 1 {
      for hi = 0; hi < h; hi = hi + 1 {
        for j = 0; j < d; j = j + 1 {
          avg[i * d + j] = avg[i * d + j] + ov[i * f + hi * d + j]
        }
      }
      for j = 0; j < d; j = j + 1 {
        avg[i * d + j] = avg[i * d + j] / h.to_double()
      }
    }
    @jax_spec.Tensor::from_array(avg, shape=[g2.num_nodes, self.out_ch])
  }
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
/// Dynamic Graph CNN (`DGCNN`) layer rebuilding feature-space `k`-NN edges on each forward pass.
pub struct DynEdgeConv {
  k : Int32
  conv : EdgeConv
}

///|
pub fn DynEdgeConv::new(
  in_ch : Int32,
  out_ch : Int32,
  k~ : Int32 = 3,
  seed~ : UInt64 = 42UL,
) -> DynEdgeConv raise @jax_spec.Refused {
  { k: if k < 1 { 1 } else { k }, conv: EdgeConv::new(in_ch, out_ch, seed~), }
}

///|
pub fn DynEdgeConv::forward(
  self : DynEdgeConv,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = x.shape()[0].to_int()
  let f = x.shape()[1].to_int()
  let xv = x.to_doubles()
  let src : Array[Int32] = []
  let dst : Array[Int32] = []
  for v = 0; v < n; v = v + 1 {
    let cands : Array[(Double, Int32)] = []
    for u = 0; u < n; u = u + 1 {
      if u == v {
        continue
      }
      let mut d2 = 0.0
      for j = 0; j < f; j = j + 1 {
        let diff = xv[v * f + j] - xv[u * f + j]
        d2 = d2 + diff * diff
      }
      cands.push((d2, u))
    }
    cands.sort_by((a, b) => {
      if a.0 < b.0 {
        -1
      } else if a.0 > b.0 {
        1
      } else {
        a.1 - b.1
      }
    })
    let limit = if self.k < cands.length() {
      self.k.to_int()
    } else {
      cands.length()
    }
    for j = 0; j < limit; j = j + 1 {
      src.push(cands[j].1)
      dst.push(v)
    }
  }
  let g = @data.GraphData::new(x.shape()[0], src, dst, x)
  @mp.MessagePassing::propagate(self.conv, g, x)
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
