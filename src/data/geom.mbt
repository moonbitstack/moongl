///|
/// 3D geometric graph with scalar node features `x` (`[N, F]`) and 3D coordinates `pos` (`[N, 3]`).
pub struct GeomGraph {
  num_nodes : Int32
  edge_src : Array[Int32]
  edge_dst : Array[Int32]
  x : @jax_spec.Tensor
  pos : @jax_spec.Tensor
}

///|
pub fn GeomGraph::new(
  num_nodes : Int32,
  edge_src : Array[Int32],
  edge_dst : Array[Int32],
  x : @jax_spec.Tensor,
  pos : @jax_spec.Tensor,
) -> GeomGraph raise @jax_spec.Refused {
  if edge_src.length() != edge_dst.length() {
    raise @jax_spec.ShapeMismatch("geom graph edge src/dst mismatch")
  }
  let psh = pos.shape()
  if psh.length() != 2 || psh[0] != num_nodes || psh[1] != 3 {
    raise @jax_spec.ShapeMismatch("geom graph pos must have shape [N, 3]")
  }
  { num_nodes, edge_src: edge_src.copy(), edge_dst: edge_dst.copy(), x, pos, }
}

///|
/// Displacement vectors `pos[dst] - pos[src]` of shape `[E, 3]`.
pub fn GeomGraph::edge_vectors(
  self : GeomGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pv = self.pos.to_doubles()
  let e = self.edge_src.length()
  let out : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = self.edge_src[k].to_int()
    let v = self.edge_dst[k].to_int()
    for d = 0; d < 3; d = d + 1 {
      out.push(pv[v * 3 + d] - pv[u * 3 + d])
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[e, 3])
}

///|
/// Euclidean distances `||pos[dst] - pos[src]||` of shape `[E, 1]`.
pub fn GeomGraph::edge_distances(
  self : GeomGraph,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pv = self.pos.to_doubles()
  let e = self.edge_src.length()
  let out : Array[Double] = []
  for k = 0; k < e; k = k + 1 {
    let u = self.edge_src[k].to_int()
    let v = self.edge_dst[k].to_int()
    let mut ss = 0.0
    for d = 0; d < 3; d = d + 1 {
      let diff = pv[v * 3 + d] - pv[u * 3 + d]
      ss = ss + diff * diff
    }
    out.push(ss.sqrt())
  }
  @jax_spec.Tensor::from_array(out, shape=[e, 1])
}

///|
/// Construct directed radius-neighbor edges `(src, dst)` within Euclidean `cutoff`.
/// Optionally caps neighbors per target node to `max_num_neighbors`.
pub fn radius_graph(
  pos : @jax_spec.Tensor,
  cutoff~ : Double = 5.0,
  max_num_neighbors? : Int32,
) -> (Array[Int32], Array[Int32]) raise @jax_spec.Refused {
  let psh = pos.shape()
  if psh.length() != 2 || psh[1] != 3 {
    raise @jax_spec.ShapeMismatch("radius_graph pos must have shape [N, 3]")
  }
  if cutoff <= 0.0 {
    raise @jax_spec.InvalidArgument("radius_graph cutoff must be positive")
  }
  let n = psh[0].to_int()
  let pv = pos.to_doubles()
  let c2 = cutoff * cutoff
  let src : Array[Int32] = []
  let dst : Array[Int32] = []
  for v = 0; v < n; v = v + 1 {
    let cands : Array[(Double, Int32)] = []
    for u = 0; u < n; u = u + 1 {
      if u == v {
        continue
      }
      let dx = pv[v * 3] - pv[u * 3]
      let dy = pv[v * 3 + 1] - pv[u * 3 + 1]
      let dz = pv[v * 3 + 2] - pv[u * 3 + 2]
      let d2 = dx * dx + dy * dy + dz * dz
      if d2 <= c2 {
        cands.push((d2, u))
      }
    }
    cands.sort_by((a, b) => {
      if a.0 < b.0 {
        -1
      } else if a.0 > b.0 {
        1
      } else {
        a.1 - b.1
      }
    })
    let limit = match max_num_neighbors {
      Some(m) => if m < cands.length() { m.to_int() } else { cands.length() }
      None => cands.length()
    }
    for k = 0; k < limit; k = k + 1 {
      src.push(cands[k].1)
      dst.push(v)
    }
  }
  (src, dst)
}

///|
/// Construct directed 3D k-nearest-neighbor edges `(src, dst)` for every point.
pub fn knn_graph_3d(
  pos : @jax_spec.Tensor,
  k~ : Int32 = 4,
) -> (Array[Int32], Array[Int32]) raise @jax_spec.Refused {
  let psh = pos.shape()
  if psh.length() != 2 || psh[1] != 3 {
    raise @jax_spec.ShapeMismatch("knn_graph_3d pos must have shape [N, 3]")
  }
  if k <= 0 {
    raise @jax_spec.InvalidArgument("knn_graph_3d k must be positive")
  }
  let n = psh[0].to_int()
  let pv = pos.to_doubles()
  let src : Array[Int32] = []
  let dst : Array[Int32] = []
  for v = 0; v < n; v = v + 1 {
    let cands : Array[(Double, Int32)] = []
    for u = 0; u < n; u = u + 1 {
      if u == v {
        continue
      }
      let dx = pv[v * 3] - pv[u * 3]
      let dy = pv[v * 3 + 1] - pv[u * 3 + 1]
      let dz = pv[v * 3 + 2] - pv[u * 3 + 2]
      cands.push((dx * dx + dy * dy + dz * dz, u))
    }
    cands.sort_by((a, b) => {
      if a.0 < b.0 {
        -1
      } else if a.0 > b.0 {
        1
      } else {
        a.1 - b.1
      }
    })
    let limit = if k < cands.length() { k.to_int() } else { cands.length() }
    for j = 0; j < limit; j = j + 1 {
      src.push(cands[j].1)
      dst.push(v)
    }
  }
  (src, dst)
}

///|
/// Deterministic synthetic water-molecule conformer pair (`(eq_geom, bent_geom)`)
/// with identical pairwise O-H bond lengths but distinct H-O-H bond angles.
pub fn water_conformers() -> (GeomGraph, GeomGraph) raise @jax_spec.Refused {
  let x = @jax_spec.Tensor::from_array([8.0, 1.0, 1.0, 1.0, 1.0, 1.0], shape=[
    3, 2,
  ])
  let r = 0.957
  let theta1 = 1.8238 // ~104.5 deg equilibrium
  let theta2 = 2.6179 // ~150 deg bent
  let p1 = @jax_spec.Tensor::from_array(
    [
      0.0,
      0.0,
      0.0,
      r,
      0.0,
      0.0,
      r * @math.cos(theta1),
      r * @math.sin(theta1),
      0.0,
    ],
    shape=[3, 3],
  )
  let p2 = @jax_spec.Tensor::from_array(
    [
      0.0,
      0.0,
      0.0,
      r,
      0.0,
      0.0,
      r * @math.cos(theta2),
      r * @math.sin(theta2),
      0.0,
    ],
    shape=[3, 3],
  )
  let src : Array[Int32] = [1, 2, 0, 0]
  let dst : Array[Int32] = [0, 0, 1, 2]
  (GeomGraph::new(3, src, dst, x, p1), GeomGraph::new(3, src, dst, x, p2))
}
