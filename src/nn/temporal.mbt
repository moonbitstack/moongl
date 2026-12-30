///|
/// Bochner random Fourier harmonic encoder for continuous time deltas `delta_t`.
pub struct BochnerTimeEnc {
  freqs : Array[Double]
}

///|
pub fn BochnerTimeEnc::new(
  dim~ : Int32 = 8,
  seed~ : UInt64 = 42UL,
) -> BochnerTimeEnc {
  let half = if dim >= 2 { dim / 2 } else { 1 }
  let mut s = seed ^ 0x9E3779B97F4A7C15UL
  let freqs = Array::makei(half.to_int(), i => {
    s = (s ^ (s >> 12)) * 0xBF58476D1CE4E5B9UL
    s = (s ^ (s >> 25)) * 0x94D049BB133111EBUL
    s = s ^ (s >> 27)
    let u = (s & 0xFFFFUL).to_double() / 65536.0
    @math.pow(10.0, -(i.to_double() / half.to_double())) * (0.5 + u)
  })
  { freqs, }
}

///|
/// Encode scalar time delta `dt` into `[cos(w_1 dt), sin(w_1 dt), ...]` scaled by `1 / sqrt(half)`.
pub fn BochnerTimeEnc::encode(
  self : BochnerTimeEnc,
  dt : Double,
) -> Array[Double] {
  let scale = 1.0 / self.freqs.length().to_double().sqrt()
  let out : Array[Double] = []
  for w in self.freqs {
    out.push(scale * @math.cos(w * dt))
    out.push(scale * @math.sin(w * dt))
  }
  out
}

///|
/// Temporal Graph Network memory bank (`TGNMemory`) updated across event streams.
pub struct TgnMemory {
  decay : Double
  last_ts : Array[Int64]
}

///|
pub fn TgnMemory::new(
  decay~ : Double = 0.5,
  num_nodes~ : Int32 = 0,
) -> TgnMemory {
  { decay, last_ts: Array::make(num_nodes.to_int(), 0L), }
}

///|
pub fn TgnMemory::rollout(
  self : TgnMemory,
  tg : @data.TemporalGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = tg.num_nodes.to_int()
  let f = tg.x.shape()[1].to_int()
  let mem = tg.x.to_doubles().copy()
  while self.last_ts.length() < n {
    self.last_ts.push(0L)
  }
  for k = 0; k < tg.src.length(); k = k + 1 {
    let u = tg.src[k].to_int()
    let v = tg.dst[k].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      for j = 0; j < f; j = j + 1 {
        mem[v * f + j] = self.decay * mem[v * f + j] +
          (1.0 - self.decay) * mem[u * f + j]
      }
      if tg.timestamps[k] > self.last_ts[v] {
        self.last_ts[v] = tg.timestamps[k]
      }
    }
  }
  @jax_spec.Tensor::from_array(mem, shape=[n, f])
}

///|
/// Continuous-time Temporal Graph Attention (`TGAT`) combining Bochner time encoding
/// with scaled dot-product attention over historical event edges.
pub struct TgatConv {
  time_enc : BochnerTimeEnc
  q_lin : @dl_nn.Linear
  k_lin : @dl_nn.Linear
  v_lin : @dl_nn.Linear
  out_dim : Int32
}

///|
pub fn TgatConv::new(
  in_ch : Int32,
  out_ch : Int32,
  time_dim~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> TgatConv raise @jax_spec.Refused {
  let t_enc = BochnerTimeEnc::new(dim=time_dim, seed~)
  let t_w = t_enc.freqs.length() * 2
  {
    time_enc: t_enc,
    q_lin: @dl_nn.Linear::new(in_ch + t_w, out_ch, bias=false, seed~),
    k_lin: @dl_nn.Linear::new(in_ch + t_w, out_ch, bias=false, seed=seed + 1UL),
    v_lin: @dl_nn.Linear::new(in_ch + t_w, out_ch, bias=false, seed=seed + 2UL),
    out_dim: out_ch,
  }
}

///|
pub fn TgatConv::forward(
  self : TgatConv,
  tg : @data.TemporalGraph,
  query_ts : Int64,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let causal = tg.as_of(query_ts)
  let n = causal.num_nodes.to_int()
  let f = causal.x.shape()[1].to_int()
  let t_w = self.time_enc.freqs.length() * 2
  let xv = causal.x.to_doubles()
  let zero_t = self.time_enc.encode(0.0)
  let q_in : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < f; j = j + 1 {
      q_in.push(xv[i * f + j])
    }
    for tv in zero_t {
      q_in.push(tv)
    }
  }
  let q_all = @dl_mod.Module::forward(
    self.q_lin,
    @jax_spec.Tensor::from_array(q_in, shape=[n, f + t_w]),
  )
  let e = causal.src.length()
  if e == 0 {
    return q_all
  }
  let src_cat : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = causal.src[k].to_int()
    for j = 0; j < f; j = j + 1 {
      src_cat.push(xv[u * f + j])
    }
    let dt = (query_ts - causal.timestamps[k]).to_double()
    for tv in self.time_enc.encode(dt) {
      src_cat.push(tv)
    }
  }
  let src_t = @jax_spec.Tensor::from_array(src_cat, shape=[e, f + t_w])
  let k_e = @dl_mod.Module::forward(self.k_lin, src_t).to_doubles()
  let v_e = @dl_mod.Module::forward(self.v_lin, src_t)
  let qv = q_all.to_doubles()
  let od = self.out_dim.to_int()
  let scale = 1.0 / od.to_double().sqrt()
  let logits : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let v = causal.dst[k].to_int()
    let mut dot = 0.0
    for j = 0; j < od; j = j + 1 {
      dot = dot + qv[v * od + j] * k_e[k * od + j]
    }
    logits.push(dot * scale)
  }
  let alpha = @mp.scatter_softmax(
    @jax_spec.Tensor::from_array(logits, shape=[e, 1]),
    causal.dst,
    causal.num_nodes,
  )
  let agg = @mp.scatter_add(
    v_e * alpha.broadcast_to([e, od]),
    causal.dst,
    causal.num_nodes,
  )
  q_all + agg
}
