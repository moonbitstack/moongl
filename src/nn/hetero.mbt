///|
/// Relational GCN (`RGCNConv`) with optional basis decomposition `num_bases`
/// to prevent parameter explosion on multi-relational graphs.
pub struct RgcnConv {
  self_lin : @dl_nn.Linear
  rel_lins : Array[@dl_nn.Linear]
  num_relations : Int32
  num_bases : Int32
  basis_coeffs : Array[Array[Double]]
}

///|
pub fn RgcnConv::new(
  in_ch : Int32,
  out_ch : Int32,
  num_relations : Int32,
  num_bases? : Int32,
  seed~ : UInt64 = 42UL,
) -> RgcnConv raise @jax_spec.Refused {
  let nb = match num_bases {
    Some(b) => if b > 0 && b < num_relations { b } else { num_relations }
    None => num_relations
  }
  let rels : Array[@dl_nn.Linear] = []
  for r = 0; r < nb; r = r + 1 {
    rels.push(
      @dl_nn.Linear::new(
        in_ch,
        out_ch,
        bias=false,
        seed=seed + r.to_uint64() + 1UL,
      ),
    )
  }
  let coeffs : Array[Array[Double]] = Array::makei(num_relations.to_int(), r => {
    Array::makei(nb.to_int(), b => {
      if nb == num_relations {
        if r == b {
          1.0
        } else {
          0.0
        }
      } else {
        1.0 / nb.to_double() + 0.05 * (((r * 7 + b * 3) % 5).to_double() - 2.0)
      }
    })
  })
  {
    self_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed~),
    rel_lins: rels,
    num_relations,
    num_bases: nb,
    basis_coeffs: coeffs,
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
  for r = 0; r < self.num_relations; r = r + 1 {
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
    let mut trans = @dl_mod.Module::forward(self.rel_lins[0], msgs) *
      @jax_spec.Tensor::scalar(self.basis_coeffs[r.to_int()][0])
    for b = 1; b < self.num_bases; b = b + 1 {
      let c = self.basis_coeffs[r.to_int()][b.to_int()]
      if c != 0.0 {
        trans = trans +
          @dl_mod.Module::forward(self.rel_lins[b.to_int()], msgs) *
          @jax_spec.Tensor::scalar(c)
      }
    }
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
  heads : Int32
}

///|
pub fn HgtConv::new(
  in_ch : Int32,
  out_ch : Int32,
  heads~ : Int32 = 1,
  seed~ : UInt64 = 42UL,
) -> HgtConv raise @jax_spec.Refused {
  let h = if heads < 1 { 1 } else { heads }
  {
    q_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed~),
    k_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed=seed + 1UL),
    v_lin: @dl_nn.Linear::new(in_ch, out_ch, bias=false, seed=seed + 2UL),
    out_dim: out_ch,
    heads: h,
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
    let d_k = f.to_double() / self.heads.to_double()
    let inv_s = 1.0 / (if d_k > 1.0e-6 { d_k } else { 1.0 }).sqrt()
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
/// Hierarchical Attention Network (`HAN`) combining node-level and semantic-level
/// attention across meta-path / edge-type subgraphs.
pub struct HanConv {
  node_lin : @dl_nn.Linear
  sem_lin : @dl_nn.Linear
}

///|
pub fn HanConv::new(
  in_ch : Int32,
  out_ch : Int32,
  seed~ : UInt64 = 42UL,
) -> HanConv raise @jax_spec.Refused {
  {
    node_lin: @dl_nn.Linear::new(in_ch, out_ch, seed~),
    sem_lin: @dl_nn.Linear::new(out_ch, 1, bias=false, seed=seed + 1UL),
  }
}

///|
pub fn HanConv::forward(
  self : HanConv,
  metapaths : Array[@data.GraphData],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if metapaths.is_empty() {
    raise @jax_spec.InvalidArgument("HanConv requires >= 1 metapath graph")
  }
  let embeddings : Array[@jax_spec.Tensor] = []
  let raw_scores : Array[Double] = []
  for mp_g in metapaths {
    let h = @dl_mod.Module::forward(self.node_lin, mp_g.x)
    let adj = mp_g.with_self_loops().symmetric_norm_adj()
    let z = @dl_nn.softmax(adj).matmul(h)
    embeddings.push(z)
    let s = @dl_mod.Module::forward(self.sem_lin, z.tanh()).mean().to_doubles()[0]
    raw_scores.push(s)
  }
  let mut mx = raw_scores[0]
  for v in raw_scores {
    if v > mx {
      mx = v
    }
  }
  let exps = raw_scores.map(v => @math.exp(v - mx))
  let mut sum_e = 0.0
  for e in exps {
    sum_e = sum_e + e
  }
  let mut acc = embeddings[0] * @jax_spec.Tensor::scalar(exps[0] / sum_e)
  for i = 1; i < embeddings.length(); i = i + 1 {
    acc = acc + embeddings[i] * @jax_spec.Tensor::scalar(exps[i] / sum_e)
  }
  acc
}

///|
/// Lift a homogeneous graph message operator across multiple relation subgraphs (`to_hetero` style).
pub fn to_hetero_aggr(
  rels : Array[(String, @data.GraphData)],
  apply_rel : (@data.GraphData) -> @jax_spec.Tensor raise @jax_spec.Refused,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if rels.is_empty() {
    raise @jax_spec.InvalidArgument(
      "to_hetero_aggr requires non-empty relations",
    )
  }
  let mut acc = apply_rel(rels[0].1)
  for i = 1; i < rels.length(); i = i + 1 {
    acc = acc + apply_rel(rels[i].1)
  }
  acc
}
