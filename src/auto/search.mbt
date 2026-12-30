///|
/// Sampled GNN architecture and hyperparameter configuration from `GnnSpace`.
pub(all) struct GnnConfig {
  conv : String
  jump : String
  norm : String
  layers : Int32
  hidden : Int32
  eps : Double
  alpha : Double
}

///|
/// Automatic graph feature enricher appending degree + `random_walk_se`.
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
/// Architectural and hyperparameter search space for AutoGL tuning via
/// `@moonopt/bo` Ask-Tell optimizers (`TpeOptimizer`, `MotpeOptimizer`, `AshaScheduler`).
pub struct GnnSpace {
  eps_min : Double
  eps_max : Double
  alpha_min : Double
  alpha_max : Double
  convs : Array[String]
  jumps : Array[String]
  norms : Array[String]
  min_layers : Int32
  max_layers : Int32
  min_hidden : Int32
  max_hidden : Int32
}

///|
pub fn GnnSpace::new(
  eps_min~ : Double = -0.5,
  eps_max~ : Double = 2.0,
  alpha_min~ : Double = 0.05,
  alpha_max~ : Double = 0.5,
  convs~ : Array[String] = ["gcn", "sage", "gin", "fagcn"],
  jumps~ : Array[String] = ["none", "cat", "max"],
  norms~ : Array[String] = ["none", "layer"],
  min_layers~ : Int32 = 1,
  max_layers~ : Int32 = 4,
  min_hidden~ : Int32 = 4,
  max_hidden~ : Int32 = 32,
) -> GnnSpace {
  {
    eps_min,
    eps_max,
    alpha_min,
    alpha_max,
    convs: convs.copy(),
    jumps: jumps.copy(),
    norms: norms.copy(),
    min_layers,
    max_layers,
    min_hidden,
    max_hidden,
  }
}

///|
fn pick_choice(choices : Array[String], raw : Double) -> String {
  if choices.length() == 0 {
    return ""
  }
  let mut idx = raw.round().to_int()
  if idx < 0 {
    idx = 0
  }
  if idx >= choices.length() {
    idx = choices.length() - 1
  }
  choices[idx]
}

///|
fn build_arch_space(
  space : GnnSpace,
) -> @opt_spec.SearchSpace raise @jax_spec.Refused {
  let sp = @opt_spec.SearchSpace::new()
    .add_float("eps", space.eps_min, space.eps_max)
    .add_float("alpha", space.alpha_min, space.alpha_max)
    .add_int("layers", space.min_layers, space.max_layers)
    .add_int("hidden", space.min_hidden, space.max_hidden)
    .add_int(
      "conv",
      0,
      if space.convs.length() > 1 {
        space.convs.length() - 1
      } else {
        0
      },
    )
    .add_int(
      "jump",
      0,
      if space.jumps.length() > 1 {
        space.jumps.length() - 1
      } else {
        0
      },
    )
    .add_int(
      "norm",
      0,
      if space.norms.length() > 1 {
        space.norms.length() - 1
      } else {
        0
      },
    ) catch {
      _ => raise @jax_spec.InvalidArgument("invalid GnnSpace bounds")
    }
  sp
}

///|
fn decode_config(space : GnnSpace, params : Map[String, Double]) -> GnnConfig {
  let eps = params.get("eps").unwrap_or(space.eps_min)
  let alpha = params.get("alpha").unwrap_or(space.alpha_min)
  let layers = params
    .get("layers")
    .unwrap_or(space.min_layers.to_double())
    .round()
    .to_int()
  let hidden = params
    .get("hidden")
    .unwrap_or(space.min_hidden.to_double())
    .round()
    .to_int()
  let conv = pick_choice(space.convs, params.get("conv").unwrap_or(0.0))
  let jump = pick_choice(space.jumps, params.get("jump").unwrap_or(0.0))
  let norm = pick_choice(space.norms, params.get("norm").unwrap_or(0.0))
  { conv, jump, norm, layers, hidden, eps, alpha, }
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
/// Searches full `GnnConfig` (conv family, jump mode, norm, depth, hidden dim,
/// `eps`, `alpha`) via `@moonopt/bo.TpeOptimizer` and `@moonopt/bo.AshaScheduler`.
pub fn tune_gnn_arch(
  objective : (GnnConfig) -> Double,
  space~ : GnnSpace = GnnSpace::new(),
  n_trials~ : Int32 = 16,
  seed~ : UInt64 = 42UL,
) -> (GnnConfig, Double) raise @jax_spec.Refused {
  if n_trials <= 0 {
    raise @jax_spec.InvalidArgument("tune_gnn_arch: n_trials must be > 0")
  }
  let sp = build_arch_space(space)
  let opt = @bo.TpeOptimizer::new(sp, seed~)
  let asha = @bo.AshaScheduler::new(min_resource=1.0, max_resource=4.0)
  let mut best_loss = 1.0e308
  let mut best_cfg = decode_config(space, Map([]))
  for tid = 0; tid < n_trials; tid = tid + 1 {
    let params = @opt_spec.AskTellOptimizer::ask(opt)
    let cfg = decode_config(space, params)
    let loss = objective(cfg)
    let _ = @opt_spec.MultiFidelityScheduler::should_prune(asha, tid, 1.0, loss)
    let tr = @opt_spec.Trial::complete(tid, params, [loss])
    @opt_spec.AskTellOptimizer::tell(opt, tr)
    if loss < best_loss {
      best_loss = loss
      best_cfg = cfg
    }
  }
  (best_cfg, best_loss)
}

///|
/// Multi-objective GNN architecture search (e.g. `(loss, cost)`) delegating to
/// `@moonopt/bo.MotpeOptimizer` and returning all evaluated `(config, obj0, obj1)` trials.
pub fn tune_gnn_motpe(
  objective : (GnnConfig) -> (Double, Double),
  space~ : GnnSpace = GnnSpace::new(),
  n_trials~ : Int32 = 16,
  seed~ : UInt64 = 42UL,
) -> Array[(GnnConfig, Double, Double)] raise @jax_spec.Refused {
  if n_trials <= 0 {
    raise @jax_spec.InvalidArgument("tune_gnn_motpe: n_trials must be > 0")
  }
  let sp = build_arch_space(space)
  let opt = @bo.MotpeOptimizer::new(sp, seed~)
  let results : Array[(GnnConfig, Double, Double)] = []
  for tid = 0; tid < n_trials; tid = tid + 1 {
    let params = @opt_spec.AskTellOptimizer::ask(opt)
    let cfg = decode_config(space, params)
    let (v0, v1) = objective(cfg)
    let tr = @opt_spec.Trial::complete(tid, params, [v0, v1])
    @opt_spec.AskTellOptimizer::tell(opt, tr)
    results.push((cfg, v0, v1))
  }
  results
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
