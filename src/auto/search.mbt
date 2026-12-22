///|
/// Result of AutoGL `GinConv` epsilon hyperparameter tuning via `moonopt/bo::solve_pso`.
pub(all) struct AutoGlResult {
  best_eps : Double
  best_loss : Double
}

///|
/// Tunes `GinConv` `eps` in `[eps_min, eps_max]` minimizing MSE against
/// `target` using `moonopt/bo::solve_pso`.
pub fn tune_gin_eps_pso(
  g : @data.GraphData,
  weight : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
  eps_min~ : Double = -0.5,
  eps_max~ : Double = 2.0,
  n_particles~ : Int32 = 8,
  max_iter~ : Int32 = 12,
  seed~ : UInt64 = 42UL,
) -> AutoGlResult raise @jax_spec.Refused {
  if eps_min >= eps_max {
    raise @jax_spec.InvalidArgument(
      "tune_gin_eps_pso: require eps_min < eps_max",
    )
  }
  let tgt_vals = target.to_doubles()
  let obj = fn(p : Array[Double]) -> Double {
    let conv = @nn.GinConv::from_weight(weight, eps=p[0])
    try {
      let out = @mp.MessagePassing::propagate(conv, g, g.x)
      let vals = out.to_doubles()
      if vals.length() != tgt_vals.length() || vals.length() == 0 {
        return 1.0e12
      }
      let mut mse = 0.0
      for i = 0; i < vals.length(); i = i + 1 {
        let d = vals[i] - tgt_vals[i]
        mse = mse + d * d
      }
      mse / vals.length().to_double()
    } catch {
      _ => 1.0e12
    }
  }
  let res = @swarm.solve_pso(
    obj,
    [eps_min],
    [eps_max],
    n_particles~,
    max_iter~,
    seed~,
  )
  let raw = res.x[0]
  let best_eps = if raw < eps_min {
    eps_min
  } else if raw > eps_max {
    eps_max
  } else {
    raw
  }
  { best_eps, best_loss: res.objective, }
}

///|
/// Automatic graph feature enricher appending normalized degree + `random_walk_se`.
pub struct AutoGraphFeat {
  rw_steps : Int32
}

///|
pub fn AutoGraphFeat::new(rw_steps~ : Int32 = 3) -> AutoGraphFeat {
  { rw_steps, }
}

///|
pub fn AutoGraphFeat::transform(
  self : AutoGraphFeat,
  g : @data.GraphData,
) -> @data.GraphData raise @jax_spec.Refused {
  let n = g.num_nodes.to_int()
  let deg = Array::make(n, 0.0)
  for d in g.edge_dst {
    if d >= 0 && d < g.num_nodes {
      deg[d.to_int()] = deg[d.to_int()] + 1.0
    }
  }
  let deg_t = @jax_spec.Tensor::from_array(deg, shape=[g.num_nodes, 1])
  let rwse = @data.random_walk_se(g, steps=self.rw_steps)
  let x_aug = @jax_spec.concat([g.x, deg_t, rwse], axis=1)
  @data.GraphData::new(g.num_nodes, g.edge_src.copy(), g.edge_dst.copy(), x_aug)
}

///|
/// Search space descriptor for `tune_gnn_tpe_asha`.
pub struct GnnSpace {
  eps_min : Double
  eps_max : Double
  alpha_min : Double
  alpha_max : Double
}

///|
pub fn GnnSpace::new(
  eps_min~ : Double = -0.5,
  eps_max~ : Double = 2.0,
  alpha_min~ : Double = 0.05,
  alpha_max~ : Double = 0.5,
) -> GnnSpace {
  { eps_min, eps_max, alpha_min, alpha_max, }
}

///|
/// Tunes `(eps, alpha)` using `@moonopt/bo.TpeOptimizer` paired with `@moonopt/bo.AshaScheduler`.
pub fn tune_gnn_tpe_asha(
  objective : (Double, Double) -> Double,
  space~ : GnnSpace = GnnSpace::new(),
  n_trials~ : Int32 = 12,
  seed~ : UInt64 = 42UL,
) -> (Double, Double, Double) raise @jax_spec.Refused {
  let sp = @opt_spec.SearchSpace::new()
    .add_float("eps", space.eps_min, space.eps_max)
    .add_float("alpha", space.alpha_min, space.alpha_max) catch {
      _ => raise @jax_spec.InvalidArgument("invalid GnnSpace bounds")
    }
  let opt = @bo.TpeOptimizer::new(sp, seed~)
  let asha = @bo.AshaScheduler::new(min_resource=1.0, max_resource=4.0)
  let mut best_loss = 1.0e308
  let mut best_eps = space.eps_min
  let mut best_alpha = space.alpha_min
  for tid = 0; tid < n_trials; tid = tid + 1 {
    let params = @opt_spec.AskTellOptimizer::ask(opt)
    let eps = params.get("eps").unwrap_or(space.eps_min)
    let alpha = params.get("alpha").unwrap_or(space.alpha_min)
    let loss = objective(eps, alpha)
    let _ = @opt_spec.MultiFidelityScheduler::should_prune(asha, tid, 1.0, loss)
    let tr = @opt_spec.Trial::complete(tid, params, [loss])
    @opt_spec.AskTellOptimizer::tell(opt, tr)
    if loss < best_loss {
      best_loss = loss
      best_eps = eps
      best_alpha = alpha
    }
  }
  (best_eps, best_alpha, best_loss)
}

///|
/// Weighted ensemble combining multiple GNN output tensors.
pub struct GraphEnsemble {
  weights : Array[Double]
}

///|
pub fn GraphEnsemble::new(weights : Array[Double]) -> GraphEnsemble {
  { weights: weights.copy(), }
}

///|
pub fn GraphEnsemble::combine(
  self : GraphEnsemble,
  preds : Array[@jax_spec.Tensor],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if preds.length() == 0 || preds.length() != self.weights.length() {
    raise @jax_spec.ShapeMismatch("GraphEnsemble preds/weights length mismatch")
  }
  let mut wsum = 0.0
  for w in self.weights {
    wsum = wsum + w
  }
  let inv = if wsum.abs() > 1.0e-12 { 1.0 / wsum } else { 1.0 }
  let mut acc = preds[0] * @jax_spec.Tensor::scalar(self.weights[0] * inv)
  for i = 1; i < preds.length(); i = i + 1 {
    acc = acc + preds[i] * @jax_spec.Tensor::scalar(self.weights[i] * inv)
  }
  acc
}

///|
/// Prototypical few-shot graph classification logits delegating to `@moondl/auto.proto_logits`.
pub fn proto_gnn_logits(
  query : @jax_spec.Tensor,
  prototypes : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.proto_logits(query, prototypes)
}

///|
/// MAML inner-loop graph adaptation delegating directly to `@moondl/auto.maml_adapt`.
pub fn maml_gnn_adapt(
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  theta : @jax_spec.Tensor,
  inner_lr~ : Double = 0.05,
  steps~ : Int32 = 3,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.maml_adapt(loss_fn, theta, inner_lr~, steps~)
}
