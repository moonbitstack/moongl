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
/// GraphSAGE layer (`X W_self + mean(X_nbr) W_nbr`).
pub struct SageConv {
  lin_self : @dl_nn.Linear
  lin_nbr : @dl_nn.Linear
}

///|
pub fn SageConv::from_weights(
  w_self : @jax_spec.Tensor,
  w_nbr : @jax_spec.Tensor,
) -> SageConv {
  {
    lin_self: @dl_nn.Linear::from_weights(w_self),
    lin_nbr: @dl_nn.Linear::from_weights(w_nbr),
  }
}

///|
pub impl @mp.MessagePassing for SageConv with fn propagate(self, g, x) {
  let e = g.edge_src.length()
  let sh = x.shape()
  let f = sh[1]
  let idx_t = @jax_spec.Tensor::from_array(Array::make(e * f.to_int(), 0.0), shape=[
    e, f,
  ])
  let _ = idx_t
  let x_vals = x.to_doubles()
  let msg_vals : Array[Double] = []
  for u in g.edge_src {
    let base = u.to_int() * f.to_int()
    for j = 0; j < f.to_int(); j = j + 1 {
      msg_vals.push(x_vals[base + j])
    }
  }
  let msgs = @jax_spec.Tensor::from_array(msg_vals, shape=[e, f])
  let agg = @mp.scatter_mean(msgs, g.edge_dst, g.num_nodes)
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
  let e = g.edge_src.length()
  let f = x.shape()[1]
  let x_vals = x.to_doubles()
  let msg_vals : Array[Double] = []
  for u in g.edge_src {
    let base = u.to_int() * f.to_int()
    for j = 0; j < f.to_int(); j = j + 1 {
      msg_vals.push(x_vals[base + j])
    }
  }
  let msgs = @jax_spec.Tensor::from_array(msg_vals, shape=[e, f])
  let sum_nbr = @mp.scatter_add(msgs, g.edge_dst, g.num_nodes)
  let h = x * @jax_spec.Tensor::scalar(1.0 + self.eps) + sum_nbr
  @dl_mod.Module::forward(self.lin, h)
}

///|
/// Graph Attention Network layer (`GatConv`) and Relational GCN (`RgcnConv`).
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
