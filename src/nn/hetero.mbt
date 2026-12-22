///|
/// Relational GCN (`RGCNConv`) aggregating per-relation typed message transformations.
pub struct RgcnConv {
  self_lin : @dl_nn.Linear
  rel_lins : Array[@dl_nn.Linear]
}

///|
pub fn RgcnConv::new(
  in_ch : Int32,
  out_ch : Int32,
  num_relations : Int32,
  seed~ : UInt64 = 42UL,
) -> RgcnConv raise @jax_spec.Refused {
  let rels : Array[@dl_nn.Linear] = []
  for r = 0; r < num_relations; r = r + 1 {
    rels.push(
      @dl_nn.Linear::new(
        in_ch,
        out_ch,
        bias=false,
        seed=seed + r.to_uint64() + 1UL,
      ),
    )
  }
  {
    self_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed~),
    rel_lins: rels,
  }
}

///|
pub fn RgcnConv::forward(
  self : RgcnConv,
  g : @data.GraphData,
  edge_type : Array[Int32],
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let mut out = @dl_mod.Module::forward(self.self_lin, x)
  for r = 0; r < self.rel_lins.length(); r = r + 1 {
    let r_src : Array[Int32] = []
    let r_dst : Array[Int32] = []
    for k = 0; k < edge_type.length(); k = k + 1 {
      if edge_type[k] == r {
        r_src.push(g.edge_src[k])
        r_dst.push(g.edge_dst[k])
      }
    }
    if r_src.length() == 0 {
      continue
    }
    let msgs = gather_src_features(x, r_src)
    let trans = @dl_mod.Module::forward(self.rel_lins[r], msgs)
    out = out + @mp.scatter_mean(trans, r_dst, g.num_nodes)
  }
  out
}

///|
/// Heterogeneous Graph Transformer layer (`HGTConv`) operating over `HeteroGraphData`.
pub struct HgtConv {
  q_lin : @dl_nn.Linear
  k_lin : @dl_nn.Linear
  v_lin : @dl_nn.Linear
  out_dim : Int32
}

///|
pub fn HgtConv::new(
  in_ch : Int32,
  out_ch : Int32,
  seed~ : UInt64 = 42UL,
) -> HgtConv raise @jax_spec.Refused {
  {
    q_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed~),
    k_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed=seed + 1UL),
    v_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed=seed + 2UL),
    out_dim: out_ch,
  }
}

///|
pub fn HgtConv::forward(
  self : HgtConv,
  hg : @data.HeteroGraphData,
) -> Map[String, @jax_spec.Tensor] raise @jax_spec.Refused {
  let out : Map[String, @jax_spec.Tensor] = Map([])
  for nt in hg.node_types() {
    let x = hg.node_feats[nt]
    out[nt] = @dl_mod.Module::forward(self.q_lin, x)
  }
  for et in hg.edge_type_names() {
    let parts = et.split(":").collect()
    if parts.length() != 3 {
      continue
    }
    let st = parts[0].to_owned()
    let dt = parts[2].to_owned()
    let (s_idx, d_idx) = hg.edge_types[et]
    if s_idx.length() == 0 {
      continue
    }
    let sx = hg.node_feats[st]
    let dx = hg.node_feats[dt]
    let k_all = @dl_mod.Module::forward(self.k_lin, sx)
    let v_all = @dl_mod.Module::forward(self.v_lin, sx)
    let q_all = @dl_mod.Module::forward(self.q_lin, dx)
    let kv = gather_src_features(k_all, s_idx).to_doubles()
    let qv = gather_src_features(q_all, d_idx).to_doubles()
    let vv = gather_src_features(v_all, s_idx)
    let e = s_idx.length()
    let f = self.out_dim.to_int()
    let inv_s = 1.0 / f.to_double().sqrt()
    let logits : Array[Double] = []
    for i = 0; i < e; i = i + 1 {
      let mut dot = 0.0
      for j = 0; j < f; j = j + 1 {
        dot = dot + qv[i * f + j] * kv[i * f + j]
      }
      logits.push(dot * inv_s)
    }
    let alpha = @mp.scatter_softmax(
      @jax_spec.Tensor::from_array(logits, shape=[e, 1]),
      d_idx,
      dx.shape()[0],
    )
    let agg = @mp.scatter_add(
      vv * alpha.broadcast_to([e, f]),
      d_idx,
      dx.shape()[0],
    )
    out[dt] = out[dt] + agg
  }
  out
}

///|
/// Knowledge-graph embedding scorers: `TransE`, `DistMult`, `ComplEx`, `RotatE`.
pub fn transe_score(
  h : ArrayView[Double],
  r : ArrayView[Double],
  t : ArrayView[Double],
) -> Double {
  let mut ss = 0.0
  for i = 0; i < h.length(); i = i + 1 {
    let d = h[i] + r[i] - t[i]
    ss = ss + d * d
  }
  -ss.sqrt()
}

///|
pub fn distmult_score(
  h : ArrayView[Double],
  r : ArrayView[Double],
  t : ArrayView[Double],
) -> Double {
  let mut acc = 0.0
  for i = 0; i < h.length(); i = i + 1 {
    acc = acc + h[i] * r[i] * t[i]
  }
  acc
}

///|
pub fn complex_score(
  h_re : ArrayView[Double],
  h_im : ArrayView[Double],
  r_re : ArrayView[Double],
  r_im : ArrayView[Double],
  t_re : ArrayView[Double],
  t_im : ArrayView[Double],
) -> Double {
  let mut acc = 0.0
  for i = 0; i < h_re.length(); i = i + 1 {
    acc = acc +
      r_re[i] * h_re[i] * t_re[i] +
      r_re[i] * h_im[i] * t_im[i] +
      r_im[i] * h_re[i] * t_im[i] -
      r_im[i] * h_im[i] * t_re[i]
  }
  acc
}

///|
pub fn rotate_score(
  h_re : ArrayView[Double],
  h_im : ArrayView[Double],
  r_phase : ArrayView[Double],
  t_re : ArrayView[Double],
  t_im : ArrayView[Double],
) -> Double {
  let mut ss = 0.0
  for i = 0; i < h_re.length(); i = i + 1 {
    let cr = @math.cos(r_phase[i])
    let sr = @math.sin(r_phase[i])
    let dre = h_re[i] * cr - h_im[i] * sr - t_re[i]
    let dim = h_re[i] * sr + h_im[i] * cr - t_im[i]
    ss = ss + dre * dre + dim * dim
  }
  -ss.sqrt()
}

///|
/// Graph GPS (`GraphTransformer`) layer combining local `GcnConv` + global self-attention.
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
pub impl @mp.MessagePassing for GpsLayer with fn propagate(self, g, x) {
  let h_local = @mp.MessagePassing::propagate(self.local_gcn, g, x)
  let q = @dl_mod.Module::forward(self.q_lin, x)
  let k = @dl_mod.Module::forward(self.k_lin, x)
  let v = @dl_mod.Module::forward(self.v_lin, x)
  let scale = @jax_spec.Tensor::scalar(1.0 / self.dim.to_double().sqrt())
  let attn = @dl_nn.softmax(q.matmul(k.transpose()) * scale)
  let h_global = attn.matmul(v)
  x + h_local + h_global
}

///|
/// Exact `E(3)`-equivariant graph neural network layer (`EGNN`).
/// Messages depend strictly on squared Euclidean distances `||pos_i - pos_j||^2`,
/// guaranteeing exact scalar invariance and 3D vector equivariance under any
/// orthogonal transformation `R` and translation `t`.
pub struct EgnnConv {
  edge_w : Double
  coord_w : Double
  node_lin : @dl_nn.Linear
}

///|
pub fn EgnnConv::new(
  dim : Int32,
  edge_w~ : Double = 0.25,
  coord_w~ : Double = 0.1,
  seed~ : UInt64 = 42UL,
) -> EgnnConv raise @jax_spec.Refused {
  { edge_w, coord_w, node_lin: @dl_nn.Linear::new(dim * 2, dim, seed~), }
}

///|
pub fn EgnnConv::forward(
  self : EgnnConv,
  g : @data.GeomGraph,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let f = g.x.shape()[1].to_int()
  let xv = g.x.to_doubles()
  let pv = g.pos.to_doubles()
  let msg_sum = Array::make(n * f, 0.0)
  let coord_delta = Array::make(n * 3, 0.0)
  for k = 0; k < g.edge_src.length(); k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    let dx = pv[v * 3] - pv[u * 3]
    let dy = pv[v * 3 + 1] - pv[u * 3 + 1]
    let dz = pv[v * 3 + 2] - pv[u * 3 + 2]
    let dist2 = dx * dx + dy * dy + dz * dz
    let phi_d = 1.0 / (1.0 + dist2)
    let mut scalar_m = 0.0
    for j = 0; j < f; j = j + 1 {
      let mij = self.edge_w * phi_d * (xv[u * f + j] + xv[v * f + j])
      msg_sum[v * f + j] = msg_sum[v * f + j] + mij
      scalar_m = scalar_m + mij
    }
    let coeff = self.coord_w * @math.tanh(scalar_m * phi_d)
    coord_delta[v * 3] = coord_delta[v * 3] + coeff * dx
    coord_delta[v * 3 + 1] = coord_delta[v * 3 + 1] + coeff * dy
    coord_delta[v * 3 + 2] = coord_delta[v * 3 + 2] + coeff * dz
  }
  let cat : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < f; j = j + 1 {
      cat.push(xv[i * f + j])
    }
    for j = 0; j < f; j = j + 1 {
      cat.push(msg_sum[i * f + j])
    }
  }
  let next_x = @dl_mod.Module::forward(
    self.node_lin,
    @jax_spec.Tensor::from_array(cat, shape=[n, 2 * f]),
  )
  let next_pos = Array::make(n * 3, 0.0)
  for i = 0; i < n * 3; i = i + 1 {
    next_pos[i] = pv[i] + coord_delta[i]
  }
  (next_x, @jax_spec.Tensor::from_array(next_pos, shape=[n, 3]))
}

///|
/// Equivariant scalar + 3D vector message-passing layer (`PaiNN`).
pub struct PaiNnLayer {
  scale : Double
}

///|
pub fn PaiNnLayer::new(scale~ : Double = 0.2) -> PaiNnLayer {
  { scale, }
}

///|
pub fn PaiNnLayer::forward(
  self : PaiNnLayer,
  g : @data.GeomGraph,
  vec_state : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let f = g.x.shape()[1].to_int()
  let xv = g.x.to_doubles()
  let pv = g.pos.to_doubles()
  let vv = vec_state.to_doubles()
  let out_s = xv.copy()
  let out_v = vv.copy()
  for k = 0; k < g.edge_src.length(); k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    let dx = pv[v * 3] - pv[u * 3]
    let dy = pv[v * 3 + 1] - pv[u * 3 + 1]
    let dz = pv[v * 3 + 2] - pv[u * 3 + 2]
    let d = (dx * dx + dy * dy + dz * dz + 1.0e-12).sqrt()
    let rbf = @math.exp(-d)
    for j = 0; j < f; j = j + 1 {
      out_s[v * f + j] = out_s[v * f + j] + self.scale * rbf * xv[u * f + j]
    }
    out_v[v * 3] = out_v[v * 3] + self.scale * rbf * (vv[u * 3] + dx / d)
    out_v[v * 3 + 1] = out_v[v * 3 + 1] +
      self.scale * rbf * (vv[u * 3 + 1] + dy / d)
    out_v[v * 3 + 2] = out_v[v * 3 + 2] +
      self.scale * rbf * (vv[u * 3 + 2] + dz / d)
  }
  (
    @jax_spec.Tensor::from_array(out_s, shape=[n, f]),
    @jax_spec.Tensor::from_array(out_v, shape=[n, 3]),
  )
}

///|
/// Temporal Graph Network memory bank (`TGNMemory`) updated across event streams.
pub struct TgnMemory {
  decay : Double
}

///|
pub fn TgnMemory::new(decay~ : Double = 0.5) -> TgnMemory {
  { decay, }
}

///|
pub fn TgnMemory::rollout(
  self : TgnMemory,
  tg : @data.TemporalGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = tg.num_nodes.to_int()
  let f = tg.x.shape()[1].to_int()
  let mem = tg.x.to_doubles().copy()
  for k = 0; k < tg.src.length(); k = k + 1 {
    let u = tg.src[k].to_int()
    let v = tg.dst[k].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      for j = 0; j < f; j = j + 1 {
        mem[v * f + j] = self.decay * mem[v * f + j] +
          (1.0 - self.decay) * mem[u * f + j]
      }
    }
  }
  @jax_spec.Tensor::from_array(mem, shape=[n, f])
}
