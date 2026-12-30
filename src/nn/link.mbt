///|
/// Double-Radius Node Labeling (`DRNL`, `SEAL` link prediction) structural label for node distances `(du, dv)`.
pub fn drnl_label(du : Int32, dv : Int32) -> Int32 {
  if du < 0 || dv < 0 {
    return 0
  }
  let d = du + dv
  let dm = if du < dv { du } else { dv }
  1 + dm + d / 2 * (d / 2 + d % 2 - 1)
}

///|
/// Pairwise BFS shortest-path distances from `root` in an undirected graph.
fn bfs_dist(g : @data.GraphData, root : Int32) -> Array[Int32] {
  let n = g.num_nodes
  let dist = Array::make(n, -1)
  if root < 0 || root >= n {
    return dist
  }
  let adj : Array[Array[Int32]] = Array::makei(n, _ => [])
  for e = 0; e < g.edge_src.length(); e = e + 1 {
    let u = g.edge_src[e]
    let v = g.edge_dst[e]
    if u >= 0 && u < n && v >= 0 && v < n {
      adj[u].push(v)
      adj[v].push(u)
    }
  }
  dist[root] = 0
  let q : Array[Int32] = [root]
  let mut head = 0
  while head < q.length() {
    let u = q[head]
    head += 1
    for v in adj[u] {
      if dist[v] == -1 {
        dist[v] = dist[u] + 1
        q.push(v)
      }
    }
  }
  dist
}

///|
/// Compute `DRNL` structural labels for every node with respect to target link `(u, v)`.
pub fn drnl_labeling(g : @data.GraphData, u : Int32, v : Int32) -> Array[Int32] {
  let du = bfs_dist(g, u)
  let dv = bfs_dist(g, v)
  Array::makei(g.num_nodes, i => {
    if i == u || i == v {
      1
    } else {
      drnl_label(du[i], dv[i])
    }
  })
}

///|
/// Weisfeiler-Lehman 1-WL subtree kernel histogram similarity between two graphs.
pub fn wl_subtree_kernel(
  g1 : @data.GraphData,
  g2 : @data.GraphData,
  iters~ : Int32 = 2,
) -> Double {
  fn color_hist(g : @data.GraphData, rounds : Int32) -> Map[String, Double] {
    let n = g.num_nodes
    let adj : Array[Array[Int32]] = Array::makei(n, _ => [])
    for e = 0; e < g.edge_src.length(); e = e + 1 {
      let u = g.edge_src[e]
      let v = g.edge_dst[e]
      if u >= 0 && u < n && v >= 0 && v < n {
        adj[u].push(v)
      }
    }
    let mut colors = Array::makei(n, i => adj[i].length().to_string())
    let hist : Map[String, Double] = Map([])
    for c in colors {
      hist[c] = hist.get(c).unwrap_or(0.0) + 1.0
    }
    for _r = 0; _r < rounds; _r = _r + 1 {
      let next = Array::makei(n, i => {
        let nbrs = adj[i].map(v => colors[v])
        nbrs.sort()
        colors[i] + "|" + nbrs.join(",")
      })
      colors = next
      for c in colors {
        hist[c] = hist.get(c).unwrap_or(0.0) + 1.0
      }
    }
    hist
  }
  let h1 = color_hist(g1, iters)
  let h2 = color_hist(g2, iters)
  let mut dot = 0.0
  for k, v1 in h1 {
    dot += v1 * h2.get(k).unwrap_or(0.0)
  }
  dot
}

///|
/// Enclosing-subgraph `SEAL` link predictor injecting `DRNL` structural labels
/// into a `GcnConv` encoder and pooling to a calibrated link probability.
pub struct SealLink {
  conv : GcnConv
  head : @dl_nn.Linear
  max_label : Int32
}

///|
pub fn SealLink::new(
  hidden~ : Int32 = 4,
  max_label~ : Int32 = 8,
  seed~ : UInt64 = 42UL,
) -> SealLink raise @jax_spec.Refused {
  {
    conv: GcnConv::new(max_label, hidden, seed~),
    head: @dl_nn.Linear::new(hidden, 1, seed=seed + 1UL),
    max_label: if max_label > 1 {
      max_label
    } else {
      2
    },
  }
}

///|
pub fn SealLink::predict_prob(
  self : SealLink,
  g : @data.GraphData,
  u : Int32,
  v : Int32,
) -> Double raise @jax_spec.Refused {
  let lbls = drnl_labeling(g, u, v)
  let n = g.num_nodes.to_int()
  let ml = self.max_label.to_int()
  let oh = Array::make(n * ml, 0.0)
  for i = 0; i < n; i = i + 1 {
    let idx = if lbls[i] < 0 {
      0
    } else if lbls[i] >= self.max_label {
      ml - 1
    } else {
      lbls[i].to_int()
    }
    oh[i * ml + idx] = 1.0
  }
  let z = @mp.MessagePassing::propagate(
    self.conv,
    g,
    @jax_spec.Tensor::from_array(oh, shape=[g.num_nodes, self.max_label]),
  ).relu()
  let pooled = z.mean(axis=0).reshape([1, z.shape()[1]])
  let logit = @dl_mod.Module::forward(self.head, pooled).to_doubles()[0]
  1.0 / (1.0 + @math.exp(-logit))
}
