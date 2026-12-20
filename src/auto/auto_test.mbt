///|
test "tune_gin_eps_pso recovers GIN eps via moonopt/bo" {
  let x = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let g = @data.GraphData::new(2, [0, 1], [1, 0], x)
  let w = @jax_spec.Tensor::from_array([0.5, -0.25, 0.25, 0.5], shape=[2, 2])
  let target = @mp.MessagePassing::propagate(
    @nn.GinConv::from_weight(w, eps=0.75),
    g,
    x,
  )
  let res = @auto.tune_gin_eps_pso(g, w, target, n_particles=10, max_iter=15)
  assert_true((res.best_eps - 0.75).abs() < 0.1)
  assert_true(res.best_loss < 0.05)
}
