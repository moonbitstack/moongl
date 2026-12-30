///|
test "tune_gnn_arch recovers optimal conv and hyperparams via TPE+ASHA" {
  let space = @auto.GnnSpace::new(
    convs=["gcn", "fagcn"],
    jumps=["none", "cat"],
    norms=["none", "layer"],
    min_layers=1,
    max_layers=3,
    min_hidden=4,
    max_hidden=16,
  )
  let obj = fn(cfg : @auto.GnnConfig) -> Double {
    let conv_pen = if cfg.conv == "fagcn" { 0.0 } else { 1.0 }
    let de = cfg.eps - 0.5
    let da = cfg.alpha - 0.25
    conv_pen + de * de + da * da
  }
  let (best_cfg, best_loss) = @auto.tune_gnn_arch(
    obj,
    space~,
    n_trials=20,
    seed=7UL,
  )
  assert_eq(best_cfg.conv, "fagcn")
  assert_true(best_loss < 0.6)
}

///|
test "tune_gnn_motpe runs multi-objective search via moonopt/bo" {
  let space = @auto.GnnSpace::new(
    convs=["gcn", "sage"],
    min_layers=1,
    max_layers=4,
    min_hidden=4,
    max_hidden=16,
  )
  let trials = @auto.tune_gnn_motpe(
    fn(cfg : @auto.GnnConfig) -> (Double, Double) {
      let err = (cfg.layers - 3).to_double().abs() * 0.1
      let cost = (cfg.layers * cfg.hidden).to_double()
      (err, cost)
    },
    space~,
    n_trials=10,
    seed=11UL,
  )
  assert_eq(trials.length(), 10)
}

///|
test "k_hop_subgraph, ProtoGnn and MamlGnn few-shot graph adaptation" {
  // 4-node chain: cluster A (0-1, feat [1,0]) and cluster B (2-3, feat [0,1])
  let x = @jax_spec.Tensor::from_array(
    [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
    shape=[4, 2],
  )
  let g = @data.GraphData::new(4, [0, 1, 2, 3], [1, 0, 3, 2], x)
  let sub = @auto.k_hop_subgraph(g, 0, hops=1)
  assert_eq(sub.num_nodes, 2)
  assert_eq(sub.edge_src.length(), 2)
  let proto = @auto.ProtoGnn::new(hops=1)
  let protos = proto.prototypes(g, [0, 2], [0, 1], n_ways=2)
  assert_eq(protos.shape(), [2, 2])
  let logits = proto.predict_logits(g, [1, 3], protos).to_doubles()
  // Node 1 belongs to class 0; node 3 belongs to class 1.
  assert_true(logits[0] > logits[1])
  assert_true(logits[3] > logits[2])
  let maml = @auto.MamlGnn::new(inner_lr=0.1, steps=3, meta_lr=0.2)
  let target = @jax_spec.Tensor::from_array([2.0, -1.0], shape=[2])
  let theta0 = @jax_spec.Tensor::from_array([0.0, 0.0], shape=[2])
  let loss_fn = fn(
    t : @jax_spec.Tensor,
  ) -> @jax_spec.Tensor raise @jax_spec.Refused {
    let diff = t - target
    (diff * diff).sum()
  }
  let adapted = maml.adapt(loss_fn, theta0)
  let updated = maml.meta_step(theta0, adapted)
  assert_true(
    loss_fn(adapted).to_doubles()[0] < loss_fn(theta0).to_doubles()[0],
  )
  assert_true(
    loss_fn(updated).to_doubles()[0] < loss_fn(theta0).to_doubles()[0],
  )
}
