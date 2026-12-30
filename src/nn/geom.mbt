///|
/// Gaussian radial basis expansion used by `SchNet` continuous-filter convolutions.
pub fn schnet_rbf(
  dist : Double,
  centers : ArrayView[Double],
  gamma~ : Double = 10.0,
) -> Array[Double] {
  Array::makei(centers.length(), k => {
    let df = dist - centers[k]
    @math.exp(-gamma * df * df)
  })
}

///|
/// Compute bond angle cosine `(v1 . v2) / (||v1|| * ||v2||)` for `DimeNet` directional message passing.
pub fn dimenet_angle_cos(
  v1 : ArrayView[Double],
  v2 : ArrayView[Double],
) -> Double {
  let mut dot = 0.0
  let mut n1 = 0.0
  let mut n2 = 0.0
  for i = 0; i < v1.length() && i < v2.length(); i = i + 1 {
    dot += v1[i] * v2[i]
    n1 += v1[i] * v1[i]
    n2 += v2[i] * v2[i]
  }
  let denom = (n1 * n2).sqrt()
  if denom <= 1.0e-12 {
    0.0
  } else {
    let c = dot / denom
    if c > 1.0 {
      1.0
    } else if c < -1.0 {
      -1.0
    } else {
      c
    }
  }
}

///|
/// `DimeNet` spherical-Bessel + Legendre angular message signature distinguishing bond angles.
pub fn dimenet_angular_basis(
  dist : Double,
  angle_cos : Double,
  cutoff~ : Double = 5.0,
) -> Array[Double] {
  let env = if dist >= cutoff {
    0.0
  } else {
    let r = dist / cutoff
    1.0 - 6.0 * r * r * r * r * r + 15.0 * r * r * r * r - 10.0 * r * r * r
  }
  let p0 = 1.0
  let p1 = angle_cos
  let p2 = 0.5 * (3.0 * angle_cos * angle_cos - 1.0)
  let rbf0 = @math.sin(@math.PI * dist / cutoff) / dist.max(1.0e-6)
  [env * rbf0 * p0, env * rbf0 * p1, env * rbf0 * p2]
}

///|
/// Exact `E(3)`-equivariant graph neural network layer (`EGNN`).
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
/// Continuous-filter radial basis molecular energy network (`SchNet`).
pub struct SchNet {
  centers : Array[Double]
  gamma : Double
  filter_lin : @dl_nn.Linear
  energy_lin : @dl_nn.Linear
}

///|
pub fn SchNet::new(
  in_ch : Int32,
  n_rbf~ : Int32 = 8,
  cutoff~ : Double = 5.0,
  gamma~ : Double = 2.0,
  seed~ : UInt64 = 42UL,
) -> SchNet raise @jax_spec.Refused {
  let centers = Array::makei(n_rbf.to_int(), i => {
    cutoff * i.to_double() / (if n_rbf > 1 { n_rbf - 1 } else { 1 }).to_double()
  })
  {
    centers,
    gamma,
    filter_lin: @dl_nn.Linear::new(n_rbf, in_ch, seed~),
    energy_lin: @dl_nn.Linear::new(in_ch, 1, seed=seed + 1UL),
  }
}

///|
pub fn SchNet::forward_energy(
  self : SchNet,
  g : @data.GeomGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let f = g.x.shape()[1].to_int()
  let dists = g.edge_distances().to_doubles()
  let e = dists.length()
  let rbf_flat : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    for v in schnet_rbf(dists[k], self.centers[:], gamma=self.gamma) {
      rbf_flat.push(v)
    }
  }
  let filters = @dl_mod.Module::forward(
    self.filter_lin,
    @jax_spec.Tensor::from_array(rbf_flat, shape=[e, self.centers.length()]),
  )
  let src_x = gather_src_features(g.x, g.edge_src)
  let agg = @mp.scatter_add(src_x * filters, g.edge_dst, g.num_nodes)
  let h = g.x + agg
  let _ = n
  let _ = f
  @dl_mod.Module::forward(self.energy_lin, h).sum()
}

///|
/// Directional message-passing molecular energy network (`DimeNet`) sensitive to bond angles.
pub struct DimeNet {
  cutoff : Double
  ang_lin : @dl_nn.Linear
  energy_lin : @dl_nn.Linear
}

///|
pub fn DimeNet::new(
  in_ch : Int32,
  cutoff~ : Double = 5.0,
  seed~ : UInt64 = 42UL,
) -> DimeNet raise @jax_spec.Refused {
  {
    cutoff,
    ang_lin: @dl_nn.Linear::new(3, in_ch, seed~),
    energy_lin: @dl_nn.Linear::new(in_ch, 1, seed=seed + 1UL),
  }
}

///|
pub fn DimeNet::forward_energy(
  self : DimeNet,
  g : @data.GeomGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let e = g.edge_src.length()
  let vecs = g.edge_vectors().to_doubles()
  let dists = g.edge_distances().to_doubles()
  let f = g.x.shape()[1].to_int()
  let n = g.num_nodes.to_int()
  let ang_acc = Array::make(n * 3, 0.0)
  for k1 = 0; k1 < e; k1 = k1 + 1 {
    let v = g.edge_dst[k1].to_int()
    let v1 = [vecs[k1 * 3], vecs[k1 * 3 + 1], vecs[k1 * 3 + 2]]
    let mut pairs = 0
    for k2 = 0; k2 < e; k2 = k2 + 1 {
      if k1 != k2 && g.edge_dst[k2].to_int() == v {
        let v2 = [vecs[k2 * 3], vecs[k2 * 3 + 1], vecs[k2 * 3 + 2]]
        let c = dimenet_angle_cos(v1[:], v2[:])
        let b = dimenet_angular_basis(dists[k1], c, cutoff=self.cutoff)
        ang_acc[v * 3] = ang_acc[v * 3] + b[0]
        ang_acc[v * 3 + 1] = ang_acc[v * 3 + 1] + b[1]
        ang_acc[v * 3 + 2] = ang_acc[v * 3 + 2] + b[2]
        pairs = pairs + 1
      }
    }
    if pairs == 0 {
      let b = dimenet_angular_basis(dists[k1], 1.0, cutoff=self.cutoff)
      ang_acc[v * 3] = ang_acc[v * 3] + b[0]
      ang_acc[v * 3 + 1] = ang_acc[v * 3 + 1] + b[1]
      ang_acc[v * 3 + 2] = ang_acc[v * 3 + 2] + b[2]
    }
  }
  let ang_h = @dl_mod.Module::forward(
    self.ang_lin,
    @jax_spec.Tensor::from_array(ang_acc, shape=[g.num_nodes, 3]),
  )
  let _ = f
  @dl_mod.Module::forward(self.energy_lin, g.x + ang_h).sum()
}

///|
/// Energy-conserving force-field wrapper computing exact conservative atomic forces
/// `F(x) = -grad_x E(x)` via `@moonjax.grad`.
pub struct ForceFieldGnn {
  energy_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused
}

///|
pub fn ForceFieldGnn::new(
  energy_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
) -> ForceFieldGnn {
  { energy_fn, }
}

///|
/// Evaluate `(energy, forces)` where `forces = -nabla_pos energy(pos)`.
pub fn ForceFieldGnn::forward(
  self : ForceFieldGnn,
  pos : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let e = (self.energy_fn)(pos)
  let g = @moonjax.grad(self.energy_fn, pos)
  (e, g * @jax_spec.Tensor::scalar(-1.0))
}
