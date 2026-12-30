// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wave7 moongl: PaddedBatch, SBM/BA-House/WL, SchNet/DimeNet, DRNL/WLKernel, Set2Set, PGExplainer, to_hetero" {
  let (g1, labels) = @data.sbm_graph(3, n_blocks=2, feat_dim=2)
  assert_eq(labels.length(), 6)
  let (g2, _) = @data.ba_house_motif()
  let pb = @data.pad_graphs([g1, g2], n_node=20, n_edge=60)
  assert_eq(pb.real_nodes, 15)
  assert_eq(pb.graph.num_nodes, 20)
  let raw_p = Array::makei(20, i => i.to_double())
  assert_eq(@data.unpad_preds(pb, raw_p[:]).length(), 15)

  let (c6, tri) = @data.wl_hard_pair()
  assert_true(@nn.wl_subtree_kernel(c6, c6) > 0.0)
  assert_true(@nn.wl_subtree_kernel(c6, tri) > 0.0)

  // SchNet RBF & DimeNet bond angle discrimination
  let rbf = @nn.schnet_rbf(1.0, [0.5, 1.0, 2.0])
  assert_true(rbf[1] > rbf[0] && rbf[1] > rbf[2])
  let b90 = @nn.dimenet_angular_basis(
    1.0,
    @nn.dimenet_angle_cos([1.0, 0.0], [0.0, 1.0]),
  )
  let b180 = @nn.dimenet_angular_basis(
    1.0,
    @nn.dimenet_angle_cos([1.0, 0.0], [-1.0, 0.0]),
  )
  assert_true((b90[1] - b180[1]).abs() > 0.5)

  // DRNL structural labels & Set2Set permutation invariance
  let lbls = @nn.drnl_labeling(g2, 4, 5)
  assert_eq(lbls[4], 1)
  assert_eq(lbls[5], 1)
  assert_eq(@nn.drnl_label(1, 2), 3)
  assert_eq(@nn.drnl_label(2, 1), 3)
  let f1 = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let f2 = @jax_spec.Tensor::from_array([3.0, 4.0, 1.0, 2.0], shape=[2, 2])
  let p1 = @nn.set2set_pool(f1, steps=2).to_doubles()
  let p2 = @nn.set2set_pool(f2, steps=2).to_doubles()
  for i = 0; i < p1.length(); i = i + 1 {
    assert_true((p1[i] - p2[i]).abs() < 1.0e-10)
  }

  // PGExplainer & to_hetero_aggr
  let es = @nn.pg_explainer_scores(g2, g2.x)
  assert_eq(es.length(), g2.edge_src.length())
  let hsum = @nn.to_hetero_aggr([("r0", g1), ("r1", g1)], g => g.x)
  assert_eq(hsum.shape(), g1.x.shape())
}

///|
test "GraphGps supports DotProduct/Flash/Linear/Mamba, PE fusion and PaddedBatch" {
  let (g, _) = @data.sbm_graph(3, n_blocks=2, feat_dim=4)
  let rwse = @data.random_walk_se(g, steps=2)
  let bias = @data.spd_pe(g)
  for
    kind in [
      @nn.GpsGlobalKind::DotProduct,
      @nn.GpsGlobalKind::Flash,
      @nn.GpsGlobalKind::Linear,
      @nn.GpsGlobalKind::Mamba,
    ] {
    let gps = @nn.GraphGps::new(
      in_dim=4,
      dim=4,
      pe_dim=2,
      layers=2,
      global_kind=kind,
      seed=13UL,
    )
    let out = gps.forward(g, g.x, pe=rwse, attn_bias=bias)
    assert_eq(out.shape(), [6, 4])
  }
  // Verify padded dummy nodes remain strictly zeroed.
  let pb = @data.pad_graphs([g], n_node=10, n_edge=40)
  let gps_pad = @nn.GraphGps::new(
    in_dim=4,
    dim=4,
    layers=1,
    global_kind=@nn.GpsGlobalKind::DotProduct,
    seed=19UL,
  )
  let out_pad = gps_pad.forward_padded(pb)
  assert_eq(out_pad.shape(), [10, 4])
  let vals = out_pad.to_doubles()
  for i = 6; i < 10; i = i + 1 {
    for j = 0; j < 4; j = j + 1 {
      assert_true(vals[i * 4 + j].abs() < 1.0e-12)
    }
  }
}
