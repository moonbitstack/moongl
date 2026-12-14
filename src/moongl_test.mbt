///|
fn assert_arr_close(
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
test "differential parity vs pytorch 2.11.0: gcn, gcn_grad_w, sage, gin" {
  let x = @jax_spec.Tensor::from_array(
    [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0],
    shape=[4, 2],
  )
  let g = @moongl.GraphData::new(4, [0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2], x)
  let w = @jax_spec.Tensor::from_array([0.5, -0.5, 1.0, 0.5], shape=[2, 2])
  let gcn = @moongl.GcnConv::from_weight(w, add_self_loops=true)
  let gcn_out = @moongl.MessagePassing::propagate(gcn, g, x)
  assert_arr_close(
    gcn_out.to_doubles(),
    [
      0.6582482904638629, -0.045875854768068436, 1.037457478565265, -0.037457478565264796,
      0.8333333333333335, -0.44570576902912773, 0.6123724356957945, -0.7499999999999998,
    ],
    1.0e-9,
  )

  let grad_w = @moonjax.grad(
    ww => {
      @moongl.MessagePassing::propagate(
        @moongl.GcnConv::from_weight(ww, add_self_loops=true),
        g,
        x,
      ).sum()
    },
    w,
  )
  assert_arr_close(
    grad_w.to_doubles(),
    [
      3.7996598285221186, 3.7996598285221186, 1.2415816237971968, 1.2415816237971968,
    ],
    1.0e-9,
  )

  let w_self = @jax_spec.Tensor::from_array([1.0, 0.0, 0.0, 1.0], shape=[2, 2])
  let w_nbr = @jax_spec.Tensor::from_array([0.5, 0.5, -0.5, 0.5], shape=[2, 2])
  let sage = @moongl.SageConv::from_weights(w_self, w_nbr)
  assert_arr_close(
    @moongl.MessagePassing::propagate(sage, g, x).to_doubles(),
    [0.5, 0.5, 0.25, 1.75, 1.5, 1.5, 2.0, 0.0],
    1.0e-9,
  )

  let gin = @moongl.GinConv::from_weight(w_self, eps=0.1)
  assert_arr_close(
    @moongl.MessagePassing::propagate(gin, g, x).to_doubles(),
    [1.1, 1.0, 2.0, 2.1, 3.1, 1.1, 3.2, -0.1],
    1.0e-9,
  )
}

///|
test "csr, scatter_max, sampler and clustergcn" {
  let x = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[4, 1])
  let g = @moongl.GraphData::new(4, [0, 1, 2], [1, 1, 3], x)
  let (indptr, indices) = g.to_csr()
  assert_eq(indptr, [0, 0, 2, 2, 3])
  assert_eq(indices.length(), 3)
  let smax = @moongl.scatter_max(
    @jax_spec.Tensor::from_array([1.0, 5.0, 2.0], shape=[3, 1]),
    [1, 1, 3],
    4,
  )
  assert_arr_close(smax.to_doubles(), [0.0, 5.0, 0.0, 2.0], 1.0e-9)
  let parts = @moongl.cluster_gcn_partition(g, 2)
  assert_eq(parts.length(), 2)
}
