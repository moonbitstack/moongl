///|
/// Random-walk structural encoding (`RWSE`): diagonal of `P^1, P^2, ..., P^steps`.
pub fn random_walk_se(
  g : GraphData,
  steps~ : Int32 = 4,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let adj = Array::make(n * n, 0.0)
  for k = 0; k < g.edge_src.length(); k = k + 1 {
    let u = g.edge_src[k].to_int()
    let v = g.edge_dst[k].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      adj[u * n + v] = adj[u * n + v] + 1.0
    }
  }
  let p = Array::make(n * n, 0.0)
  for u = 0; u < n; u = u + 1 {
    let mut deg = 0.0
    for v = 0; v < n; v = v + 1 {
      deg = deg + adj[u * n + v]
    }
    if deg > 0.0 {
      for v = 0; v < n; v = v + 1 {
        p[u * n + v] = adj[u * n + v] / deg
      }
    }
  }
  let out = Array::make(n * steps.to_int(), 0.0)
  let mut cur = p.copy()
  for s = 0; s < steps.to_int(); s = s + 1 {
    for i = 0; i < n; i = i + 1 {
      out[i * steps.to_int() + s] = cur[i * n + i]
    }
    if s < steps.to_int() - 1 {
      let next = Array::make(n * n, 0.0)
      for i = 0; i < n; i = i + 1 {
        for k = 0; k < n; k = k + 1 {
          let pik = cur[i * n + k]
          if pik != 0.0 {
            for j = 0; j < n; j = j + 1 {
              next[i * n + j] = next[i * n + j] + pik * p[k * n + j]
            }
          }
        }
      }
      cur = next
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[g.num_nodes, steps])
}

///|
/// Symmetric normalized Laplacian positional encoding (`LapPE`) using Jacobi eigendecomposition.
/// Set `sign_flip=true` during training to randomly flip eigenvector signs using `seed`.
pub fn laplacian_pe(
  g : GraphData,
  k~ : Int32 = 2,
  sign_flip~ : Bool = false,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let norm_a = g.symmetric_norm_adj().to_doubles()
  let lap = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      lap[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - norm_a[i * n + j]
    }
  }
  let vecs = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    vecs[i * n + i] = 1.0
  }
  for _sweep = 0; _sweep < 30; _sweep = _sweep + 1 {
    for p = 0; p < n; p = p + 1 {
      for q = p + 1; q < n; q = q + 1 {
        let apq = lap[p * n + q]
        if apq.abs() < 1.0e-12 {
          continue
        }
        let app = lap[p * n + p]
        let aqq = lap[q * n + q]
        let tau = (aqq - app) / (2.0 * apq)
        let t = if tau >= 0.0 {
          1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
          -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        }
        let c = 1.0 / (1.0 + t * t).sqrt()
        let s = t * c
        for i = 0; i < n; i = i + 1 {
          let aip = lap[i * n + p]
          let aiq = lap[i * n + q]
          lap[i * n + p] = c * aip - s * aiq
          lap[i * n + q] = s * aip + c * aiq
        }
        for j = 0; j < n; j = j + 1 {
          let apj = lap[p * n + j]
          let aqj = lap[q * n + j]
          lap[p * n + j] = c * apj - s * aqj
          lap[q * n + j] = s * apj + c * aqj
        }
        for i = 0; i < n; i = i + 1 {
          let vip = vecs[i * n + p]
          let viq = vecs[i * n + q]
          vecs[i * n + p] = c * vip - s * viq
          vecs[i * n + q] = s * vip + c * viq
        }
      }
    }
  }
  let order : Array[(Double, Int32)] = []
  for i = 0; i < n; i = i + 1 {
    order.push((lap[i * n + i], i))
  }
  order.sort_by(fn(a, b) {
    if a.0 < b.0 {
      -1
    } else if a.0 > b.0 {
      1
    } else {
      a.1 - b.1
    }
  })
  let out = Array::make(n * k.to_int(), 0.0)
  for c = 0; c < k.to_int(); c = c + 1 {
    let mode_pos = if c + 1 < n { c + 1 } else { c % n }
    let col_idx = order[mode_pos].1.to_int()
    let sign = if sign_flip {
      let h = (seed ^ (c.to_uint64() * 0x9E3779B97F4A7C15UL)) & 1UL
      if h == 0UL {
        1.0
      } else {
        -1.0
      }
    } else {
      1.0
    }
    for i = 0; i < n; i = i + 1 {
      out[i * k.to_int() + c] = sign * vecs[i * n + col_idx]
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[g.num_nodes, k])
}

///|
/// All-pairs shortest-path distance matrix (`Graphormer` spatial bias) via BFS.
/// Unreachable pairs are encoded as `-1.0`.
pub fn spd_pe(g : GraphData) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let adj : Array[Array[Int32]] = Array::makei(n, _ => [])
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    let u = g.edge_src[e].to_int()
    let v = g.edge_dst[e].to_int()
    if u >= 0 && u < n && v >= 0 && v < n {
      adj[u].push(v)
      adj[v].push(u)
    }
  }
  let out = Array::make(n * n, -1.0)
  for src = 0; src < n; src = src + 1 {
    let dist = Array::make(n, -1)
    dist[src] = 0
    let q : Array[Int32] = [src]
    let mut head = 0
    while head < q.length() {
      let u = q[head].to_int()
      head = head + 1
      for v in adj[u] {
        let vi = v.to_int()
        if dist[vi] == -1 {
          dist[vi] = dist[u] + 1
          q.push(v)
        }
      }
    }
    for dst = 0; dst < n; dst = dst + 1 {
      out[src * n + dst] = dist[dst].to_double()
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[g.num_nodes, g.num_nodes])
}
