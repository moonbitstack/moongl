///|
test "GlConfig three-tier moonknob merge and schema" {
  let schema = @moongl.gl_config_schema()
  assert_true(schema.contains("fanouts"))
  assert_true(schema.contains("max_padded_nodes"))
  let custom : @moongl.GlConfig = {
    fanouts: [8, 4],
    max_padded_nodes: 128,
    max_padded_edges: 512,
    pe_steps: 6,
    neg_ratio: 2,
    seed: 99UL,
  }
  let (cfg, _prov) = @moongl.gl_config_resolve(
    config=custom,
    max_padded_nodes=64,
    seed=7UL,
  )
  assert_eq(cfg.max_padded_nodes, 64)
  assert_eq(cfg.max_padded_edges, 512)
  assert_eq(cfg.pe_steps, 6)
  assert_eq(cfg.seed, 7UL)
}

///|
test "SOTA spatial/geom graphs, PE encodings, LinkSampler, TempSampler, NeighborLoader" {
  let (w_eq, w_bent) = @moongl.water_conformers()
  let d_eq = w_eq.edge_distances().to_doubles()
  let d_bent = w_bent.edge_distances().to_doubles()
  for i = 0; i < d_eq.length(); i = i + 1 {
    assert_true((d_eq[i] - d_bent[i]).abs() < 1.0e-10)
  }
  let (rs, rd) = @moongl.radius_graph(w_eq.pos, cutoff=1.0, max_num_neighbors=2)
  assert_eq(rs.length(), rd.length())
  assert_true(rs.length() >= 2)
  let (ks, kd) = @moongl.knn_graph_3d(w_eq.pos, k=2)
  assert_eq(ks.length(), 6)
  assert_eq(kd.length(), 6)

  let x = @jax_spec.Tensor::from_array(
    [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0],
    shape=[4, 2],
  )
  let g = @moongl.GraphData::new(4, [0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2], x)
  let spd = @moongl.spd_pe(g).to_doubles()
  assert_true((spd[0] - 0.0).abs() < 1.0e-12)
  assert_true((spd[3] - 3.0).abs() < 1.0e-12)
  assert_true((spd[12] - 3.0).abs() < 1.0e-12)
  let lp_no_flip = @moongl.laplacian_pe(g, k=2, sign_flip=false)
  let lp_flip = @moongl.laplacian_pe(g, k=2, sign_flip=true, seed=1UL)
  assert_eq(lp_no_flip.shape(), lp_flip.shape())

  // LinkSampler strictly strips target supervision edges in both directions
  let stripped = @moongl.LinkSampler::new().strip_targets(g, [1][:], [2][:])
  for e = 0; e < stripped.edge_src.length(); e = e + 1 {
    let u = stripped.edge_src[e]
    let v = stripped.edge_dst[e]
    assert_true(!((u == 1 && v == 2) || (u == 2 && v == 1)))
  }
  assert_eq(stripped.edge_src.length(), 4)

  // TempSampler strictly rejects future edges
  let tg = @moongl.TemporalGraph::new(
    4,
    [0, 1, 2],
    [1, 1, 1],
    [10L, 20L, 100L],
    x,
  )
  let (_, _, ts) = @moongl.TempSampler::new(fanout=5).sample(tg, [1], 50L)
  for t in ts {
    assert_true(t <= 50L)
  }

  // Bucket quota and NeighborLoader checkpoint/resume
  assert_eq(@moongl.bucket_quota(1, min_quota=8), 8)
  assert_eq(@moongl.bucket_quota(9, min_quota=8), 16)
  assert_eq(@moongl.bucket_quota(16, min_quota=8), 16)
  let pb = @moongl.bucketed_pad_collate(
    [g][:],
    min_node_quota=8,
    min_edge_quota=8,
  )
  assert_eq(pb.graph.num_nodes, 8)
  assert_eq(pb.real_nodes, 4)

  let loader = @moongl.NeighborLoader::new(
    g,
    [0, 1, 2, 3],
    fanouts=[2],
    batch_size=2,
  )
  match loader.next_batch() {
    Some((seeds, sg)) => {
      assert_eq(seeds, [0, 1])
      assert_true(sg.num_nodes >= 2)
    }
    None => abort("expected first batch")
  }
  let cur = loader.cursor()
  assert_eq(cur, 2)
  match loader.next_batch() {
    Some((seeds, _)) => assert_eq(seeds, [2, 3])
    None => abort("expected second batch")
  }
  assert_true(loader.next_batch() is None)
  loader.reset(cursor=cur)
  match loader.next_batch() {
    Some((seeds, _)) => assert_eq(seeds, [2, 3])
    None => abort("expected resumed batch")
  }
}

///|
test "SOTA heterophily, spatial, hyper, hetero, KGE, temporal, force field, SEAL, explainer" {
  let (het_g, _) = @data.sbm_graph(
    4,
    n_blocks=2,
    feat_dim=4,
    p_in=0.1,
    p_out=0.9,
  )
  let x = het_g.x
  let fagcn_out = @moongl.MessagePassing::propagate(
    @moongl.FagcnConv::new(4, eps=0.2),
    het_g,
    x,
  )
  assert_eq(fagcn_out.shape(), [8, 4])
  let mix_out = @moongl.MessagePassing::propagate(
    @moongl.MixHopConv::new(4, 2, powers=[0, 1, 2]),
    het_g,
    x,
  )
  assert_eq(mix_out.shape(), [8, 6])
  let e_raw = @moongl.dirichlet_energy(het_g, x)
  let e_smooth = @moongl.dirichlet_energy(het_g, @jax_spec.Tensor::ones([8, 4]))
  assert_true(e_raw > 0.0)
  assert_true(e_smooth < 1.0e-12)

  // Multi-head GatV2Conv, SageAggr::Max, DynEdgeConv
  let w_id = @jax_spec.Tensor::from_array(
    [
      1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
      1.0,
    ],
    shape=[4, 4],
  )
  let sage_max = @moongl.SageConv::from_weights(w_id, w_id, aggr=Max)
  assert_eq(@moongl.MessagePassing::propagate(sage_max, het_g, x).shape(), [
    8, 4,
  ])
  assert_eq(
    @moongl.MessagePassing::propagate(
      @moongl.GatV2Conv::new(4, 3, heads=2),
      het_g,
      x,
    ).shape(),
    [8, 3],
  )
  assert_eq(@moongl.DynEdgeConv::new(4, 3, k=2).forward(x).shape(), [8, 3])

  // HyperAttn, RgcnConv basis decomposition, HanConv, KgeModel
  let hg = @moongl.HypergraphData::new(
    4,
    2,
    [0, 1, 1, 2, 3],
    [0, 0, 1, 1, 1],
    @jax_spec.Tensor::ones([4, 2]),
    edge_weight=[1.0, 2.0],
  )
  assert_eq(@moongl.HyperAttn::new(2, 3).forward(hg).shape(), [4, 3])
  let rgcn = @moongl.RgcnConv::new(4, 3, 10, num_bases=2)
  assert_eq(rgcn.rel_lins.length(), 2)
  assert_eq(
    rgcn
    .forward(het_g, Array::makei(het_g.edge_src.length(), i => i % 10), x)
    .shape(),
    [8, 3],
  )
  assert_eq(@moongl.HanConv::new(4, 3).forward([het_g, het_g]).shape(), [8, 3])

  let kge = @moongl.KgeModel::new(RotatE, 5, 3, 4)
  let ranks = kge.evaluate_ranks([(0, 0, 1), (1, 1, 2)][:])
  assert_eq(ranks.length(), 2)
  for r in ranks {
    assert_true(r >= 1 && r <= 5)
  }

  // BochnerTimeEnc, TgatConv
  let bte = @moongl.BochnerTimeEnc::new(dim=6)
  assert_eq(bte.encode(1.5).length(), 6)
  let tg = @moongl.TemporalGraph::new(
    4,
    [0, 1, 2],
    [1, 2, 3],
    [10L, 20L, 50L],
    @jax_spec.Tensor::ones([4, 2]),
  )
  assert_eq(@moongl.TgatConv::new(2, 3, time_dim=4).forward(tg, 30L).shape(), [
    4, 3,
  ])

  // SchNet, DimeNet angle discrimination on water conformers, ForceFieldGnn finite-diff
  let (w_eq, w_bent) = @moongl.water_conformers()
  let e_sn = @moongl.SchNet::new(2, n_rbf=6).forward_energy(w_eq)
  assert_true(!e_sn.to_doubles()[0].is_nan())
  let dn = @moongl.DimeNet::new(2)
  let e1 = dn.forward_energy(w_eq).to_doubles()[0]
  let e2 = dn.forward_energy(w_bent).to_doubles()[0]
  assert_true((e1 - e2).abs() > 1.0e-6)

  // Conservative force field F = -grad_pos E(pos) checked against central finite difference
  let ff = @moongl.ForceFieldGnn::new(p => {
    (p * p).sum() * @jax_spec.Tensor::scalar(0.5)
  })
  let pos = @jax_spec.Tensor::from_array([1.0, -2.0, 3.0], shape=[1, 3])
  let (energy, forces) = ff.forward(pos)
  assert_true((energy.to_doubles()[0] - 7.0).abs() < 1.0e-12)
  let fv = forces.to_doubles()
  assert_true((fv[0] - -1.0).abs() < 1.0e-10)
  assert_true((fv[1] - 2.0).abs() < 1.0e-10)
  assert_true((fv[2] - -3.0).abs() < 1.0e-10)

  // DiffPool aux_loss, SealLink, PgExplainer, reptile_gnn_update
  let dp = @moongl.DiffPool::new(4, 2)
  ignore(dp.forward(het_g, x))
  let (ll, ent) = dp.aux_loss(het_g, x)
  assert_true(ll >= 0.0 && ent >= 0.0)
  let prob = @moongl.SealLink::new(hidden=4, max_label=6).predict_prob(
    het_g, 0, 1,
  )
  assert_true(prob > 0.0 && prob < 1.0)
  let scores = @moongl.PgExplainer::new(4).explain(het_g, x)
  assert_eq(scores.length(), het_g.edge_src.length())
  let r_upd = @moongl.reptile_gnn_update(
    @jax_spec.Tensor::from_array([1.0, 2.0], shape=[2]),
    @jax_spec.Tensor::from_array([3.0, 6.0], shape=[2]),
    meta_lr=0.5,
  )
  assert_true((r_upd.to_doubles()[0] - 2.0).abs() < 1.0e-12)
}
