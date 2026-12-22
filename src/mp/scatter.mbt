///|
/// Open sparse message passing contract.
pub(open) trait MessagePassing {
  fn propagate(Self, @data.GraphData, @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused
}

///|
/// Differentiable sparse `scatter_add` via incidence matrix `S * src` (`[N, E] @ [E, F]`).
pub fn scatter_add(
  src : @jax_spec.Tensor,
  dst_idx : Array[Int32],
  num_nodes : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let e = dst_idx.length()
  let n = num_nodes.to_int()
  let s_mat = Array::make(n * e, 0.0)
  for k = 0; k < e; k = k + 1 {
    let d = dst_idx[k].to_int()
    if d >= 0 && d < n {
      s_mat[d * e + k] = 1.0
    }
  }
  let s_t = @jax_spec.Tensor::from_array(s_mat, shape=[num_nodes, e])
  s_t.matmul(src)
}

///|
pub fn scatter_mean(
  src : @jax_spec.Tensor,
  dst_idx : Array[Int32],
  num_nodes : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let added = scatter_add(src, dst_idx, num_nodes)
  let n = num_nodes.to_int()
  let cnt = Array::make(n, 0.0)
  for d in dst_idx {
    let di = d.to_int()
    if di >= 0 && di < n {
      cnt[di] = cnt[di] + 1.0
    }
  }
  let inv = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    inv[i] = if cnt[i] > 0.0 { 1.0 / cnt[i] } else { 0.0 }
  }
  let scale = @jax_spec.Tensor::from_array(inv, shape=[num_nodes, 1]).broadcast_to(
    added.shape(),
  )
  added * scale
}

///|
pub fn scatter_max(
  src : @jax_spec.Tensor,
  dst_idx : Array[Int32],
  num_nodes : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = src.shape()
  let f = sh[1].to_int()
  let n = num_nodes.to_int()
  let vals = src.to_doubles()
  let out = Array::make(n * f, -1.0e18)
  let has = Array::make(n, false)
  for k = 0; k < dst_idx.length(); k = k + 1 {
    let d = dst_idx[k].to_int()
    if d >= 0 && d < n {
      for j = 0; j < f; j = j + 1 {
        let v = vals[k * f + j]
        if !has[d] || v > out[d * f + j] {
          out[d * f + j] = v
        }
      }
      has[d] = true
    }
  }
  for i = 0; i < n; i = i + 1 {
    if !has[i] {
      for j = 0; j < f; j = j + 1 {
        out[i * f + j] = 0.0
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[num_nodes, sh[1]])
}
