///|
/// Modular Graph GPS (`GraphTransformer`) layer combining local `GcnConv`
/// message passing with global scaled dot-product self-attention and optional
/// `Graphormer`-style shortest-path spatial bias.
pub struct GpsLayer {
  local_gcn : GcnConv
  q_lin : @dl_nn.Linear
  k_lin : @dl_nn.Linear
  v_lin : @dl_nn.Linear
  dim : Int32
}

///|
pub fn GpsLayer::new(
  dim : Int32,
  seed~ : UInt64 = 42UL,
) -> GpsLayer raise @jax_spec.Refused {
  {
    local_gcn: GcnConv::new(dim, dim, seed~),
    q_lin: @dl_nn.Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    k_lin: @dl_nn.Linear::new(dim, dim, bias=false, seed=seed + 2UL),
    v_lin: @dl_nn.Linear::new(dim, dim, bias=false, seed=seed + 3UL),
    dim,
  }
}

///|
/// Forward pass supporting optional additive spatial attention bias (`[N, N]`).
pub fn GpsLayer::forward_with_bias(
  self : GpsLayer,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
  attn_bias? : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h_local = @mp.MessagePassing::propagate(self.local_gcn, g, x)
  let q = @dl_mod.Module::forward(self.q_lin, x)
  let k = @dl_mod.Module::forward(self.k_lin, x)
  let v = @dl_mod.Module::forward(self.v_lin, x)
  let scale = @jax_spec.Tensor::scalar(1.0 / self.dim.to_double().sqrt())
  let raw_scores = q.matmul(k.transpose()) * scale
  let scores = match attn_bias {
    Some(bias) => raw_scores + bias
    None => raw_scores
  }
  let attn = @dl_nn.softmax(scores)
  let h_global = attn.matmul(v)
  x + h_local + h_global
}

///|
pub impl @mp.MessagePassing for GpsLayer with fn propagate(self, g, x) {
  self.forward_with_bias(g, x)
}
