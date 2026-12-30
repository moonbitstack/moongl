///|
/// Hypergraph convolution (`D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2} X W_l`).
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
  let prop = hg.norm_propagation()
  let xw = @dl_mod.Module::forward(self.lin, hg.x)
  prop.matmul(xw)
}

///|
/// Attention-weighted hypergraph convolution (`HypergraphAttention`).
pub struct HyperAttn {
  lin : @dl_nn.Linear
  att : @dl_nn.Linear
}

///|
pub fn HyperAttn::new(
  in_ch : Int32,
  out_ch : Int32,
  seed~ : UInt64 = 42UL,
) -> HyperAttn raise @jax_spec.Refused {
  {
    lin: @dl_nn.Linear::new(in_ch, out_ch, seed~),
    att: @dl_nn.Linear::new(2 * out_ch, 1, bias=false, seed=seed + 1UL),
  }
}

///|
pub fn HyperAttn::forward(
  self : HyperAttn,
  hg : @data.HypergraphData,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = hg.num_nodes.to_int()
  let m = hg.num_hyperedges.to_int()
  let h = @dl_mod.Module::forward(self.lin, hg.x)
  let f = h.shape()[1].to_int()
  let hv = h.to_doubles()
  // Build hyperedge prototype embeddings by averaging member node features
  let e_sum = Array::make(m * f, 0.0)
  let e_cnt = Array::make(m, 0.0)
  for k = 0; k < hg.incidence_node.length(); k = k + 1 {
    let ni = hg.incidence_node[k].to_int()
    let ei = hg.incidence_edge[k].to_int()
    e_cnt[ei] = e_cnt[ei] + 1.0
    for j = 0; j < f; j = j + 1 {
      e_sum[ei * f + j] = e_sum[ei * f + j] + hv[ni * f + j]
    }
  }
  for ei = 0; ei < m; ei = ei + 1 {
    if e_cnt[ei] > 0.0 {
      for j = 0; j < f; j = j + 1 {
        e_sum[ei * f + j] = e_sum[ei * f + j] / e_cnt[ei]
      }
    }
  }
  let pairs : Array[Double] = []
  let e_msgs : Array[Double] = []
  for k = 0; k < hg.incidence_node.length(); k = k + 1 {
    let ni = hg.incidence_node[k].to_int()
    let ei = hg.incidence_edge[k].to_int()
    for j = 0; j < f; j = j + 1 {
      pairs.push(hv[ni * f + j])
    }
    for j = 0; j < f; j = j + 1 {
      pairs.push(e_sum[ei * f + j])
      e_msgs.push(e_sum[ei * f + j])
    }
  }
  let e_inc = hg.incidence_node.length()
  let logits = @dl_mod.Module::forward(
    self.att,
    @jax_spec.Tensor::from_array(pairs, shape=[e_inc, 2 * f]),
  )
  let alpha = @mp.scatter_softmax(logits, hg.incidence_node, hg.num_nodes)
  let msg_t = @jax_spec.Tensor::from_array(e_msgs, shape=[e_inc, f])
  let _ = n
  @mp.scatter_add(
    msg_t * alpha.broadcast_to([e_inc, f]),
    hg.incidence_node,
    hg.num_nodes,
  )
}
