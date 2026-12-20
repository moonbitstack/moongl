///|
fn assert_close_v2(
  got : Array[Double],
  want : Array[Double],
  tol : Double,
) -> Unit raise {
  assert_eq(got.length(), want.length())
  for i = 0; i < got.length(); i = i + 1 {
    let diff = (got[i] - want[i]).abs()
    if diff > tol {
      abort(
        "idx \{i}: expected \{want[i]}, got \{got[i]} (diff=\{diff} > \{tol})",
      )
    }
  }
}

///|
test "scatter_softmax forward and custom_vjp backward parity vs dense masked softmax" {
  // 4 edges: dst = [0, 0, 1, 1]
  let dst = [0, 0, 1, 1]
  let logits = @jax_spec.Tensor::from_array([1.2, -0.4, 2.5, 0.3], shape=[4, 1])
  let weights = @jax_spec.Tensor::from_array([0.7, -1.1, 0.3, 1.5], shape=[4, 1])

  let got_s = @moongl.scatter_softmax(logits, dst, 2)
  let sv = got_s.to_doubles()
  // Dense reference for each segment of length 2
  let e0 = @math.exp(1.2 - 1.2)
  let e1 = @math.exp(-0.4 - 1.2)
  let e2 = @math.exp(2.5 - 2.5)
  let e3 = @math.exp(0.3 - 2.5)
  let want_s = [e0 / (e0 + e1), e1 / (e0 + e1), e2 / (e2 + e3), e3 / (e2 + e3)]
  assert_close_v2(sv, want_s, 1.0e-12)

  // Analytic gradient of sum(w * scatter_softmax(z)) wrt z
  let grad_z = @moonjax.grad(
    z => (@moongl.scatter_softmax(z, dst, 2) * weights).sum(),
    logits,
  )
  let wv = weights.to_doubles()
  let d0 = want_s[0] * wv[0] + want_s[1] * wv[1]
  let d1 = want_s[2] * wv[2] + want_s[3] * wv[3]
  let want_g = [
    want_s[0] * (wv[0] - d0),
    want_s[1] * (wv[1] - d0),
    want_s[2] * (wv[2] - d1),
    want_s[3] * (wv[3] - d1),
  ]
  assert_close_v2(grad_z.to_doubles(), want_g, 1.0e-12)
}

///|
test "EgnnConv exact E(3) invariance and equivariance under 3D rotation and translation" {
  let x = @jax_spec.Tensor::from_array([1.0, 2.0, -1.0, 0.5, 0.2, 1.5], shape=[
    3, 2,
  ])
  let p_raw = [0.0, 0.0, 0.0, 1.2, -0.4, 0.8, -0.5, 1.5, 0.3]
  let pos = @jax_spec.Tensor::from_array(p_raw, shape=[3, 3])
  let g1 = @moongl.GeomGraph::new(3, [0, 1, 2, 1], [1, 0, 1, 2], x, pos)
  let egnn = @moongl.EgnnConv::new(2, edge_w=0.3, coord_w=0.15, seed=7UL)
  let (h1, p1) = egnn.forward(g1)

  // Real 3D orthogonal rotation matrix R = Rz(0.7) * Rx(-0.4) + translation t
  let cz = @math.cos(0.7)
  let sz = @math.sin(0.7)
  let cx = @math.cos(-0.4)
  let sx = @math.sin(-0.4)
  let r_mat = [cz, -sz * cx, sz * sx, sz, cz * cx, -cz * sx, 0.0, sx, cx]
  let t = [3.5, -2.1, 7.2]
  let p_rot = Array::make(9, 0.0)
  for i = 0; i < 3; i = i + 1 {
    for a = 0; a < 3; a = a + 1 {
      let mut acc = t[a]
      for b = 0; b < 3; b = b + 1 {
        acc = acc + r_mat[a * 3 + b] * p_raw[i * 3 + b]
      }
      p_rot[i * 3 + a] = acc
    }
  }
  let g2 = @moongl.GeomGraph::new(
    3,
    [0, 1, 2, 1],
    [1, 0, 1, 2],
    x,
    @jax_spec.Tensor::from_array(p_rot, shape=[3, 3]),
  )
  let (h2, p2) = egnn.forward(g2)

  // Scalar node features strictly invariant
  assert_close_v2(h2.to_doubles(), h1.to_doubles(), 1.0e-10)

  // Transformed coordinates equal R * p1 + t
  let p1v = p1.to_doubles()
  let want_p2 = Array::make(9, 0.0)
  for i = 0; i < 3; i = i + 1 {
    for a = 0; a < 3; a = a + 1 {
      let mut acc = t[a]
      for b = 0; b < 3; b = b + 1 {
        acc = acc + r_mat[a * 3 + b] * p1v[i * 3 + b]
      }
      want_p2[i * 3 + a] = acc
    }
  }
  assert_close_v2(p2.to_doubles(), want_p2, 1.0e-10)
}

///|
test "from_relational cutoff_time, BatchGraph DataLoader, encodings and link metrics" {
  let users = @col.DataFrame::new([
    @col.Series::from_i64("user_id", [1L, 2L]),
    @col.Series::from_f64("age", [25.0, 35.0]),
  ]) catch {
    _ => abort("users failed")
  }
  let orders = @col.DataFrame::new([
    @col.Series::from_i64("order_id", [10L, 11L, 12L]),
    @col.Series::from_i64("user_id", [1L, 1L, 2L]),
    @col.Series::from_i64("ts", [100L, 500L, 150L]),
    @col.Series::from_f64("amount", [20.0, 999.0, 40.0]),
  ]) catch {
    _ => abort("orders failed")
  }
  let rel = @dataset.RelationalDataset::new(
    Map([("users", users), ("orders", orders)]),
    [
      @dataset.RelationEdge::new(
        "users",
        "user_id",
        "orders",
        "user_id",
        time_col="ts",
      ),
    ],
  ) catch {
    _ => abort("rel failed")
  }
  let hg = @moongl.from_relational(rel, cutoff_time=200L)
  assert_eq(hg.node_feats["orders"].shape()[0], 2)
  assert_eq(hg.edge_type_names().length(), 1)

  // BatchGraph + GraphDataset + @moondata/pipe.DataLoader
  let g1 = @moongl.GraphData::new(
    2,
    [0, 1],
    [1, 0],
    @jax_spec.Tensor::ones([2, 2]),
  )
  let g2 = @moongl.GraphData::new(
    3,
    [0, 1],
    [1, 2],
    @jax_spec.Tensor::ones([3, 2]),
  )
  let gds = @moongl.GraphDataset::new([g1, g2])
  let ds = gds.as_dataset() catch { _ => abort("ds failed") }
  let loader = @pipe.DataLoader::new(
    ds,
    @data_sample.SequentialSampler::new(2),
    @moongl.batch_graph_collate(),
    config=@pipe.LoaderConfig::resolve(batch_size=2),
  ) catch {
    _ => abort("loader failed")
  }
  match (loader.next_batch() catch { _ => abort("batch failed") }) {
    Some(bg) => {
      assert_eq(bg.num_graphs, 2)
      assert_eq(bg.graph.num_nodes, 5)
      assert_eq(@moongl.global_add_pool(bg.graph.x, bg).shape(), [2, 2])
      assert_eq(@moongl.global_mean_pool(bg.graph.x, bg).shape(), [2, 2])
      assert_eq(@moongl.global_max_pool(bg.graph.x, bg).shape(), [2, 2])
    }
    None => abort("expected batch")
  }

  // Structural/positional encodings & link metrics
  assert_eq(@moongl.random_walk_se(g2, steps=3).shape(), [3, 3])
  assert_eq(@moongl.laplacian_pe(g2, k=2).shape(), [3, 2])
  assert_true(@moongl.link_hits_at_k([1, 5, 20][:], k=10) > 0.6)
  assert_true(
    @moongl.link_mrr([[1.0, 0.0], [0.0, 1.0]], [[0.9, 0.1], [0.2, 0.8]]) > 0.9,
  )
}

///|
test "GNN zoo, hetero/KG, temporal, samplers, pooling, explainer, GraphLayer and auto" {
  let x = @jax_spec.Tensor::from_array(
    [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0],
    shape=[4, 2],
  )
  let g = @moongl.GraphData::new(4, [0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2], x)

  assert_eq(
    @moongl.MessagePassing::propagate(@moongl.ChebConv::new(2, 3, k=3), g, x).shape(),
    [4, 3],
  )
  assert_eq(
    @moongl.MessagePassing::propagate(@moongl.SgcConv::new(2, 3, k=2), g, x).shape(),
    [4, 3],
  )
  assert_eq(
    @moongl.MessagePassing::propagate(
      @moongl.AppnpConv::new(k=4, alpha=0.2),
      g,
      x,
    ).shape(),
    [4, 2],
  )
  assert_eq(
    @moongl.MessagePassing::propagate(@moongl.GatV2Conv::new(2, 3), g, x).shape(),
    [4, 3],
  )
  assert_eq(
    @moongl.MessagePassing::propagate(@moongl.EdgeConv::new(2, 3), g, x).shape(),
    [4, 3],
  )
  assert_eq(
    @moongl.MessagePassing::propagate(@moongl.PnaConv::new(2, 3), g, x).shape(),
    [4, 3],
  )
  assert_eq(
    @moongl.MessagePassing::propagate(@moongl.GpsLayer::new(2), g, x).shape(),
    [4, 2],
  )

  // 16-layer GCNII stays finite and non-collapsed
  let gcn2 = @moongl.Gcn2Conv::new(2, alpha=0.15, beta=0.3)
  let mut h = x
  for _l = 0; _l < 16; _l = _l + 1 {
    h = gcn2.forward_with_h0(g, h, x)
  }
  for v in h.to_doubles() {
    assert_true(!v.is_nan() && !v.is_inf())
  }

  // HypergraphConv, RgcnConv, HgtConv, KG scorers, PaiNN, TGNMemory
  let hg = @moongl.HypergraphData::new(
    4,
    2,
    [0, 1, 1, 2, 3],
    [0, 0, 1, 1, 1],
    x,
  )
  assert_eq(@moongl.HypergraphConv::new(2, 3).forward(hg).shape(), [4, 3])
  assert_eq(
    @moongl.RgcnConv::new(2, 3, 2).forward(g, [0, 0, 1, 1, 0, 1], x).shape(),
    [4, 3],
  )
  let hetero = @moongl.HeteroGraphData::new()
  hetero.add_node_type("a", x)
  hetero.add_edge_type("a", "rel", "a", [0, 1], [1, 2])
  assert_eq(@moongl.HgtConv::new(2, 2).forward(hetero)["a"].shape(), [4, 2])
  assert_true(
    @moongl.transe_score([1.0, 0.0][:], [0.0, 1.0][:], [1.0, 1.0][:]) > -1.0e-9,
  )
  assert_true(
    @moongl.distmult_score([1.0, 2.0][:], [1.0, 1.0][:], [1.0, 2.0][:]) > 4.0,
  )
  assert_true(
    @moongl.complex_score(
      [1.0][:],
      [0.0][:],
      [1.0][:],
      [0.0][:],
      [1.0][:],
      [0.0][:],
    ) >
    0.5,
  )
  assert_true(
    @moongl.rotate_score([1.0][:], [0.0][:], [0.0][:], [1.0][:], [0.0][:]) >
    -1.0e-9,
  )

  let pos = @jax_spec.Tensor::zeros([4, 3])
  let gg = @moongl.GeomGraph::new(4, [0, 1], [1, 2], x, pos)
  let (ps, pv) = @moongl.PaiNnLayer::new().forward(gg, pos)
  assert_eq(ps.shape(), [4, 2])
  assert_eq(pv.shape(), [4, 3])

  let tg = @moongl.TemporalGraph::new(
    4,
    [0, 1, 2],
    [1, 2, 3],
    [10L, 20L, 50L],
    x,
  )
  assert_eq(tg.as_of(25L).src.length(), 2)
  assert_eq(@moongl.TgnMemory::new().rollout(tg.as_of(25L)).shape(), [4, 2])

  // Samplers
  let saint = @moongl.GraphSaintSampler::new(node_budget=3).sample(g)
  assert_eq(saint.node_ids.length(), saint.node_norm.length())
  let clusters = @moongl.ClusterGcnSampler::new(num_clusters=2).partition_subgraphs(
    g,
  )
  for sg in clusters {
    for u in sg.edge_src {
      assert_true(u >= 0 && u < sg.num_nodes)
    }
    for v in sg.edge_dst {
      assert_true(v >= 0 && v < sg.num_nodes)
    }
  }
  let (ns, nd) = @moongl.NegativeEdgeSampler::new().sample(g, 3)
  assert_eq(ns.length(), nd.length())
  let ep = @moongl.GraphEpisodicSampler::new(n_way=2, k_shot=1, q_query=1).sample([
      0, 0, 1, 1,
    ],
  )
  assert_eq(ep.support_nodes.length(), 2)

  // Pooling & GnnExplainer
  assert_eq(@moongl.TopKPool::new(2, ratio=0.5).forward(x).x.shape(), [2, 2])
  assert_eq(@moongl.SagPool::new(2, ratio=0.5).forward(g, x).x.shape(), [2, 2])
  let (dx, da) = @moongl.DiffPool::new(2, 2).forward(g, x)
  assert_eq(dx.shape(), [2, 2])
  assert_eq(da.shape(), [2, 2])
  let ew = @moongl.GnnExplainer::new(steps=5).explain_edges(
    g,
    x,
    @jax_spec.Tensor::ones([2, 2]),
  )
  assert_eq(ew.length(), g.edge_src.length())

  // GraphLayer implements @moondl/module.Module
  let mod_layer = @moongl.GraphLayer::new(@moongl.GcnConv::new(2, 2), g)
  assert_eq(@dl_mod.Module::forward(mod_layer, x).shape(), [4, 2])

  // Auto subpackage: AutoGraphFeat, tune_gnn_tpe_asha, GraphEnsemble, meta-learning
  let aug = @moongl.AutoGraphFeat::new(rw_steps=2).transform(g)
  assert_eq(aug.x.shape(), [4, 5])
  let (_, _, best_l) = @moongl.tune_gnn_tpe_asha(
    (e, a) => (e - 0.5) * (e - 0.5) + (a - 0.2) * (a - 0.2),
    n_trials=8,
  )
  assert_true(best_l < 1.0)
  let ens = @moongl.GraphEnsemble::new([1.0, 1.0]).combine([x, x])
  assert_close_v2(ens.to_doubles(), x.to_doubles(), 1.0e-12)
  assert_eq(
    @moongl.proto_gnn_logits(x, @jax_spec.Tensor::ones([2, 2])).shape(),
    [4, 2],
  )
  let theta = @jax_spec.Tensor::from_array([2.0, -2.0], shape=[2])
  let adapted = @moongl.maml_gnn_adapt(
    t => (t * t).sum(),
    theta,
    inner_lr=0.1,
    steps=2,
  )
  assert_true(adapted.to_doubles()[0].abs() < 2.0)
}
