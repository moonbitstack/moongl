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
    let conv = GinConv::from_weight(weight, eps=p[0])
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
  let res = @bo.solve_pso(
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
