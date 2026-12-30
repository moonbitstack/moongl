///|
/// Global sequence/attention branch backend selector for `GraphGpsBlock`.
pub(all) enum GpsGlobalKind {
  DotProduct
  Flash
  Linear
  Mamba
}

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

///|
fn silu_tensor(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let vals = x.to_doubles()
  let out = Array::makei(vals.length(), i => {
    let v = vals[i]
    v / (1.0 + @math.exp(-v))
  })
  @jax_spec.Tensor::from_array(out, shape=x.shape())
}

///|
fn apply_node_mask(
  x : @jax_spec.Tensor,
  node_mask : Array[Double],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = x.shape()[0].to_int()
  let d = x.shape()[1].to_int()
  let vals = x.to_doubles()
  for i = 0; i < n; i = i + 1 {
    let m = if i < node_mask.length() { node_mask[i] } else { 1.0 }
    if m == 0.0 {
      for j = 0; j < d; j = j + 1 {
        vals[i * d + j] = 0.0
      }
    }
  }
  @jax_spec.Tensor::from_array(vals, shape=[n, d])
}

///|
fn build_mask_bias(
  n : Int32,
  node_mask : Array[Double],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let ni = n.to_int()
  let bias = Array::make(ni * ni, 0.0)
  for i = 0; i < ni; i = i + 1 {
    for j = 0; j < ni; j = j + 1 {
      if j < node_mask.length() && node_mask[j] == 0.0 {
        bias[i * ni + j] = -1.0e9
      }
    }
  }
  @jax_spec.Tensor::from_array(bias, shape=[n, n])
}

///|
/// Single Pre-Norm GraphGPS block pairing an arbitrary pluggable local
/// `&@mp.MessagePassing` operator with a selectable global attention/SSM branch
/// (`DotProduct` with optional `Graphormer` spatial bias, `Flash`, `Linear`, or `Mamba`)
/// and a SwiGLU feed-forward residual network.
pub struct GraphGpsBlock {
  local_mp : &@mp.MessagePassing
  global_kind : GpsGlobalKind
  ln1 : @dl_nn.LayerNorm
  ln2 : @dl_nn.LayerNorm
  q_lin : @dl_nn.Linear
  k_lin : @dl_nn.Linear
  v_lin : @dl_nn.Linear
  o_lin : @dl_nn.Linear
  mamba : @dl_ssm.MambaBlock?
  ff_gate : @dl_nn.Linear
  ff_up : @dl_nn.Linear
  ff_down : @dl_nn.Linear
  dim : Int32
}

///|
pub fn GraphGpsBlock::new(
  dim : Int32,
  local_mp : &@mp.MessagePassing,
  global_kind~ : GpsGlobalKind = GpsGlobalKind::DotProduct,
  ff_mult~ : Int32 = 2,
  seed~ : UInt64 = 42UL,
) -> GraphGpsBlock raise @jax_spec.Refused {
  let ff_dim = dim * (if ff_mult > 0 { ff_mult } else { 1 })
  let mamba = match global_kind {
    GpsGlobalKind::Mamba => Some(@dl_ssm.MambaBlock::new(dim))
    _ => None
  }
  {
    local_mp,
    global_kind,
    ln1: @dl_nn.LayerNorm::new(dim),
    ln2: @dl_nn.LayerNorm::new(dim),
    q_lin: @dl_nn.Linear::new(dim, dim, bias=false, seed=seed + 1UL),
    k_lin: @dl_nn.Linear::new(dim, dim, bias=false, seed=seed + 2UL),
    v_lin: @dl_nn.Linear::new(dim, dim, bias=false, seed=seed + 3UL),
    o_lin: @dl_nn.Linear::new(dim, dim, bias=false, seed=seed + 4UL),
    mamba,
    ff_gate: @dl_nn.Linear::new(dim, ff_dim, bias=false, seed=seed + 5UL),
    ff_up: @dl_nn.Linear::new(dim, ff_dim, bias=false, seed=seed + 6UL),
    ff_down: @dl_nn.Linear::new(ff_dim, dim, bias=false, seed=seed + 7UL),
    dim,
  }
}

///|
pub fn GraphGpsBlock::forward(
  self : GraphGpsBlock,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
  attn_bias? : @jax_spec.Tensor,
  node_mask? : Array[Double],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h_norm = @dl_mod.Module::forward(self.ln1, x)
  let h_local = @mp.MessagePassing::propagate(self.local_mp, g, h_norm)
  let h_global_raw = match self.global_kind {
    GpsGlobalKind::DotProduct => {
      let q = @dl_mod.Module::forward(self.q_lin, h_norm)
      let k = @dl_mod.Module::forward(self.k_lin, h_norm)
      let v = @dl_mod.Module::forward(self.v_lin, h_norm)
      let scale = @jax_spec.Tensor::scalar(1.0 / self.dim.to_double().sqrt())
      let mut scores = q.matmul(k.transpose()) * scale
      match attn_bias {
        Some(bias) => scores = scores + bias
        None => ()
      }
      match node_mask {
        Some(mask) => scores = scores + build_mask_bias(g.num_nodes, mask)
        None => ()
      }
      @dl_nn.softmax(scores).matmul(v)
    }
    GpsGlobalKind::Flash => {
      let q = @dl_mod.Module::forward(self.q_lin, h_norm)
      let k = @dl_mod.Module::forward(self.k_lin, h_norm)
      let v = @dl_mod.Module::forward(self.v_lin, h_norm)
      @dl_attn.flash_attn_tiled(q, k, v)
    }
    GpsGlobalKind::Linear => {
      let q = @dl_mod.Module::forward(self.q_lin, h_norm)
      let k = @dl_mod.Module::forward(self.k_lin, h_norm)
      let v = @dl_mod.Module::forward(self.v_lin, h_norm)
      @dl_attn.linear_attn(q, k, v)
    }
    GpsGlobalKind::Mamba => {
      let blk = match self.mamba {
        Some(m) => m
        None => @dl_ssm.MambaBlock::new(self.dim)
      }
      let n = h_norm.shape()[0].to_int()
      let d = h_norm.shape()[1].to_int()
      let vals = h_norm.to_doubles()
      let seq : Array[@jax_spec.Tensor] = []
      for i = 0; i < n; i = i + 1 {
        let row = Array::makei(d, j => vals[i * d + j])
        seq.push(@jax_spec.Tensor::from_array(row, shape=[1, d]))
      }
      let out_seq = blk.forward_seq(seq)
      @jax_spec.concat(out_seq, axis=0)
    }
  }
  let h_global = @dl_mod.Module::forward(self.o_lin, h_global_raw)
  let h_mid = x + h_local + h_global
  let u = @dl_mod.Module::forward(self.ln2, h_mid)
  let gate = silu_tensor(@dl_mod.Module::forward(self.ff_gate, u))
  let up = @dl_mod.Module::forward(self.ff_up, u)
  let ff_out = @dl_mod.Module::forward(self.ff_down, gate * up)
  let h_out = h_mid + ff_out
  match node_mask {
    Some(mask) => apply_node_mask(h_out, mask)
    None => h_out
  }
}

///|
/// Multi-layer GraphGPS network fusing optional `LapPE`/`RWSE` positional/structural
/// encodings with stacked `GraphGpsBlock` layers, supporting both dynamic graphs
/// and static-shape `PaddedBatch` inputs.
pub struct GraphGps {
  in_proj : @dl_nn.Linear?
  blocks : Array[GraphGpsBlock]
  dim : Int32
  pe_dim : Int32
}

///|
pub fn GraphGps::new(
  in_dim~ : Int32,
  dim~ : Int32,
  pe_dim~ : Int32 = 0,
  layers~ : Int32 = 2,
  global_kind~ : GpsGlobalKind = GpsGlobalKind::DotProduct,
  local_factory? : (Int32, UInt64) -> &@mp.MessagePassing raise @jax_spec.Refused,
  seed~ : UInt64 = 42UL,
) -> GraphGps raise @jax_spec.Refused {
  let fused_dim = in_dim + pe_dim
  let in_proj = if fused_dim != dim {
    Some(@dl_nn.Linear::new(fused_dim, dim, seed~))
  } else {
    None
  }
  let blocks : Array[GraphGpsBlock] = []
  for i = 0; i < layers; i = i + 1 {
    let s = seed + (i.to_uint64() + 1UL) * 100UL
    let local_mp : &@mp.MessagePassing = match local_factory {
      Some(factory) => factory(dim, s)
      None => GcnConv::new(dim, dim, seed=s)
    }
    blocks.push(GraphGpsBlock::new(dim, local_mp, global_kind~, seed=s))
  }
  { in_proj, blocks, dim, pe_dim, }
}

///|
pub fn GraphGps::forward(
  self : GraphGps,
  g : @data.GraphData,
  x : @jax_spec.Tensor,
  pe? : @jax_spec.Tensor,
  attn_bias? : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let mut h = match pe {
    Some(p) => @jax_spec.concat([x, p], axis=1)
    None => x
  }
  match self.in_proj {
    Some(proj) => h = @dl_mod.Module::forward(proj, h)
    None => ()
  }
  for blk in self.blocks {
    h = blk.forward(g, h, attn_bias?)
  }
  h
}

///|
/// Static-shape `PaddedBatch` forward pass zeroing dummy nodes and masking them
/// out of attention scores so padded slots never contaminate real node states.
pub fn GraphGps::forward_padded(
  self : GraphGps,
  batch : @data.PaddedBatch,
  pe? : @jax_spec.Tensor,
  attn_bias? : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let mut h = match pe {
    Some(p) => @jax_spec.concat([batch.graph.x, p], axis=1)
    None => batch.graph.x
  }
  match self.in_proj {
    Some(proj) => h = @dl_mod.Module::forward(proj, h)
    None => ()
  }
  h = apply_node_mask(h, batch.node_mask)
  for blk in self.blocks {
    h = blk.forward(batch.graph, h, attn_bias?, node_mask=batch.node_mask)
  }
  h
}

///|
pub impl @mp.MessagePassing for GraphGps with fn propagate(self, g, x) {
  self.forward(g, x)
}
