---
name: moongl
description: Graph Neural Network framework in MoonBit over moondl and moonjax (GraphData CSR/COO, MessagePassing, NeighborSampler, GcnConv/SageConv/GinConv/GatConv).
---

# moongl

Use `moonbitstack/moongl` for graph neural networks and sparse message passing.

```mbt
test "skill gcn" {
  let g = @moongl.GraphData::new(2, [0], [1], @moongl.Tensor::ones([2, 2]))
  let gcn = @moongl.GcnConv::new(2, 2)
  let out = @moongl.MessagePassing::propagate(gcn, g, g.x)
  assert_eq(out.shape(), [2, 2])
}
```
