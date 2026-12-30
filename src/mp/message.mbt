///|
/// Numerically stable, differentiable segment softmax over destination node indices `dst_idx`.
/// Registered via `@moonjax/spec.custom_vjp` with exact segment VJP:
/// `g_i = s_i * (gy_i - sum_{j in seg(i)} gy_j * s_j)`.
pub fn scatter_softmax(
  logits : @jax_spec.Tensor,
  dst_idx : Array[Int32],
  num_nodes : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let e = dst_idx.length()
  let n = num_nodes.to_int()
  let dst = dst_idx.copy()
  let fwd : (Array[@jax_spec.Tensor]) -> (
    @jax_spec.Tensor,
    Array[@jax_spec.Tensor],
  ) raise @jax_spec.Refused = args => {
    let x = args[0]
    let sh = x.shape()
    let f = if sh.length() == 2 { sh[1].to_int() } else { 1 }
    let vals = x.to_doubles()
    let max_per = Array::make(n * f, -1.0e308)
    let has = Array::make(n, false)
    for k = 0; k < e; k = k + 1 {
      let d = dst[k].to_int()
      if d >= 0 && d < n {
        for j = 0; j < f; j = j + 1 {
          let v = vals[k * f + j]
          if !has[d] || v > max_per[d * f + j] {
            max_per[d * f + j] = v
          }
        }
        has[d] = true
      }
    }
    let exps = Array::make(e * f, 0.0)
    let sum_per = Array::make(n * f, 0.0)
    for k = 0; k < e; k = k + 1 {
      let d = dst[k].to_int()
      if d >= 0 && d < n {
        for j = 0; j < f; j = j + 1 {
          let ev = @math.exp(vals[k * f + j] - max_per[d * f + j])
          exps[k * f + j] = ev
          sum_per[d * f + j] = sum_per[d * f + j] + ev
        }
      }
    }
    let out = Array::make(e * f, 0.0)
    for k = 0; k < e; k = k + 1 {
      let d = dst[k].to_int()
      if d >= 0 && d < n {
        for j = 0; j < f; j = j + 1 {
          let den = sum_per[d * f + j]
          out[k * f + j] = if den > 0.0 { exps[k * f + j] / den } else { 0.0 }
        }
      }
    }
    let y = @jax_spec.Tensor::from_array(out, shape=sh)
    (y, [y])
  }
  let bwd : (Array[@jax_spec.Tensor], @jax_spec.Tensor) -> Array[
    @jax_spec.Tensor,
  ] raise @jax_spec.Refused = (res, gy) => {
    let s = res[0]
    let sh = s.shape()
    let f = if sh.length() == 2 { sh[1].to_int() } else { 1 }
    let sv = s.to_doubles()
    let gyv = gy.to_doubles()
    let dot_per = Array::make(n * f, 0.0)
    for k = 0; k < e; k = k + 1 {
      let d = dst[k].to_int()
      if d >= 0 && d < n {
        for j = 0; j < f; j = j + 1 {
          dot_per[d * f + j] = dot_per[d * f + j] +
            sv[k * f + j] * gyv[k * f + j]
        }
      }
    }
    let gx = Array::make(e * f, 0.0)
    for k = 0; k < e; k = k + 1 {
      let d = dst[k].to_int()
      if d >= 0 && d < n {
        for j = 0; j < f; j = j + 1 {
          gx[k * f + j] = sv[k * f + j] * (gyv[k * f + j] - dot_per[d * f + j])
        }
      }
    }
    [@jax_spec.Tensor::from_array(gx, shape=sh)]
  }
  @jax_spec.custom_vjp(fwd, bwd, [logits])
}

///|
/// Differentiable segment max routing gradients strictly to argmax edge positions.
pub fn scatter_max_diff(
  src : @jax_spec.Tensor,
  dst_idx : Array[Int32],
  num_nodes : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let e = dst_idx.length()
  let n = num_nodes.to_int()
  let dst = dst_idx.copy()
  let fwd : (Array[@jax_spec.Tensor]) -> (
    @jax_spec.Tensor,
    Array[@jax_spec.Tensor],
  ) raise @jax_spec.Refused = args => {
    let x = args[0]
    let sh = x.shape()
    let f = sh[1].to_int()
    let vals = x.to_doubles()
    let out = Array::make(n * f, -1.0e308)
    let argmax = Array::make(n * f, -1.0)
    let has = Array::make(n, false)
    for k = 0; k < e; k = k + 1 {
      let d = dst[k].to_int()
      if d >= 0 && d < n {
        for j = 0; j < f; j = j + 1 {
          let v = vals[k * f + j]
          if !has[d] || v > out[d * f + j] {
            out[d * f + j] = v
            argmax[d * f + j] = k.to_double()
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
    let y = @jax_spec.Tensor::from_array(out, shape=[num_nodes, sh[1]])
    let am = @jax_spec.Tensor::from_array(argmax, shape=[num_nodes, sh[1]])
    (y, [am])
  }
  let bwd : (Array[@jax_spec.Tensor], @jax_spec.Tensor) -> Array[
    @jax_spec.Tensor,
  ] raise @jax_spec.Refused = (res, gy) => {
    let am = res[0].to_doubles()
    let gyv = gy.to_doubles()
    let f = gy.shape()[1].to_int()
    let gx = Array::make(e * f, 0.0)
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < f; j = j + 1 {
        let k = am[i * f + j].to_int()
        if k >= 0 && k < e {
          gx[k * f + j] = gx[k * f + j] + gyv[i * f + j]
        }
      }
    }
    [@jax_spec.Tensor::from_array(gx, shape=[e, f])]
  }
  @jax_spec.custom_vjp(fwd, bwd, [src])
}

///|
/// Principal Neighbourhood Aggregation combining `[Mean, Max, Min, Std]`
/// with `[Identity, Amplification, Attenuation]` degree scalers (`[N, 12 * F]`).
pub struct PnaAggregator {
  avg_deg_log : Double
}

///|
pub fn PnaAggregator::new(avg_deg_log~ : Double = 1.0) -> PnaAggregator {
  { avg_deg_log: if avg_deg_log > 1.0e-6 { avg_deg_log } else { 1.0 }, }
}

///|
pub fn PnaAggregator::aggregate(
  self : PnaAggregator,
  msgs : @jax_spec.Tensor,
  dst_idx : Array[Int32],
  num_nodes : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let e = dst_idx.length()
  let n = num_nodes.to_int()
  let f = msgs.shape()[1].to_int()
  let mv = msgs.to_doubles()
  let cnt = Array::make(n, 0.0)
  let sum = Array::make(n * f, 0.0)
  let sq = Array::make(n * f, 0.0)
  let mx = Array::make(n * f, -1.0e308)
  let mn = Array::make(n * f, 1.0e308)
  let has = Array::make(n, false)
  for k = 0; k < e; k = k + 1 {
    let d = dst_idx[k].to_int()
    if d >= 0 && d < n {
      cnt[d] = cnt[d] + 1.0
      for j = 0; j < f; j = j + 1 {
        let v = mv[k * f + j]
        sum[d * f + j] = sum[d * f + j] + v
        sq[d * f + j] = sq[d * f + j] + v * v
        if !has[d] || v > mx[d * f + j] {
          mx[d * f + j] = v
        }
        if !has[d] || v < mn[d * f + j] {
          mn[d * f + j] = v
        }
      }
      has[d] = true
    }
  }
  let out_f = 12 * f
  let out = Array::make(n * out_f, 0.0)
  for i = 0; i < n; i = i + 1 {
    if !has[i] {
      continue
    }
    let c = cnt[i]
    let log_d = @math.ln(c + 1.0)
    let amp = log_d / self.avg_deg_log
    let att = if log_d > 1.0e-6 { self.avg_deg_log / log_d } else { 1.0 }
    let scalers = [1.0, amp, att]
    for j = 0; j < f; j = j + 1 {
      let mean_v = sum[i * f + j] / c
      let var_v = sq[i * f + j] / c - mean_v * mean_v
      let std_v = if var_v > 0.0 { var_v.sqrt() } else { 0.0 }
      let aggs = [mean_v, mx[i * f + j], mn[i * f + j], std_v]
      for ai = 0; ai < 4; ai = ai + 1 {
        for si = 0; si < 3; si = si + 1 {
          out[i * out_f + (ai * 3 + si) * f + j] = aggs[ai] * scalers[si]
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[num_nodes, out_f])
}

///|
/// Adapter exposing any `MessagePassing` layer bound to a `GraphData` as a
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
pub impl[L : MessagePassing] @dl_mod.Module for GraphLayer[L] with fn forward(
  self,
  x,
) {
  MessagePassing::propagate(self.layer, self.graph, x)
}

///|
pub impl[L : MessagePassing] @dl_mod.Module for GraphLayer[L] with fn split(
  _self,
  prefix~,
) {
  let _ = prefix
  @dl_mod.StateDict::empty()
}

///|
pub impl[L : MessagePassing] @dl_mod.Module for GraphLayer[L] with fn merge(
  self,
  _state,
  prefix~,
) {
  let _ = prefix
  self
}

///|
pub impl[L : MessagePassing] @dl_mod.Module for GraphLayer[L] with fn summary_name(
  self,
) {
  self.name
}
