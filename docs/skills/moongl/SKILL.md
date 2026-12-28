---
name: moongl
description: Graph neural network framework in MoonBit over moondl and moonjax (GraphData CSR/COO, HeteroGraphData, HypergraphData, padded BatchGraph, differentiable MessagePassing, samplers, GCN/GAT/SAGE/GIN and the wider GNN zoo, AutoGL).
---

# moongl

Use `moonbitstack/moongl` for graph neural networks and sparse message passing.

## Quick start

```mbt
test "skill gcn" {
  let g = @moongl.GraphData::new(2, [0], [1], @moongl.Tensor::ones([2, 2]))
  let gcn = @moongl.GcnConv::new(2, 2)
  let out = @moongl.MessagePassing::propagate(gcn, g, g.x)
  assert_eq(out.shape(), [2, 2])
}
```

## Graph data

- `GraphData::new(num_nodes, edge_src, edge_dst, x)` stores directed COO edges and node features.
- `to_csr()` returns `(row_ptr, col_idx)` grouped by destination.
- `with_self_loops()` and `symmetric_norm_adj()` prepare GCN-style adjacency.

```mbt
test "skill csr" {
  let g = @moongl.GraphData::new(3, [0, 1], [1, 2], @moongl.Tensor::ones([3, 2]))
  let (row_ptr, col_idx) = g.to_csr()
  assert_eq(row_ptr, ([0, 0, 1, 2] : Array[Int32]))
  assert_eq(col_idx, ([0, 1] : Array[Int32]))
}
```

## Layers and sampling

- Layers: `GcnConv`, `GatConv`, `SageConv`, `GinConv`; run them through `MessagePassing::propagate`.
- `NeighborSampler::new(fanout=10)` bounds neighbours per seed; `cluster_gcn_partition(g, k)` builds ClusterGCN partitions.
- `@moongl.tune_gin_eps_pso` searches the GIN epsilon with PSO; `nn` and `auto` add the wider layer zoo and AutoGL helpers.
