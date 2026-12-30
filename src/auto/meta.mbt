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

///|
/// Reptile outer-loop parameter update delegating directly to `@moondl/auto.reptile_update`.
pub fn reptile_gnn_update(
  theta : @jax_spec.Tensor,
  adapted : @jax_spec.Tensor,
  meta_lr~ : Double = 0.1,
) -> @jax_spec.Tensor {
  @dl_auto.reptile_update(theta, adapted, meta_lr~)
}
