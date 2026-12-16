# moongl

Graph Neural Network framework in MoonBit over `moondl` and `moonjax` (`GraphData` CSR/COO, differentiable sparse `MessagePassing`, `NeighborSampler`/`ClusterGCN`, and `GcnConv`/`GatConv`/`SageConv`/`GinConv`).

## Packages

| Package | Responsibility |
| :---: | :--- |
| `data` | `GraphData` (COO/CSR, `with_self_loops`, `symmetric_norm_adj`), `HeteroGraphData` |
| `mp` | `MessagePassing` trait, differentiable `scatter_add`, `scatter_mean`, `scatter_max` |
| `sample` | `NeighborSampler`, `cluster_gcn_partition` |
| `nn` | `GcnConv`, `SageConv`, `GinConv`, `GatConv` |
| `laws` | Formally proved CSR/fanout/cluster invariants (`moon prove`) |

## Quick Start

```mbt
test "readme quick start" {
  let g = @moongl.GraphData::new(
    3,
    [0, 1],
    [1, 2],
    @moongl.Tensor::ones([3, 2]),
  )
  let gcn = @moongl.GcnConv::new(2, 2)
  let out = @moongl.MessagePassing::propagate(gcn, g, g.x)
  assert_eq(out.shape(), [3, 2])
}
```

## Consistency

| Layer / Op | Reference | Max Error |
| :---: | :---: | :---: |
| `GcnConv` forward & `grad` | `PyTorch 2.11.0` | `< 1e-9` |
| `SageConv` & `GinConv` | `PyTorch 2.11.0` | `< 1e-9` |

## Conformance

- GCN/GAT/GraphSAGE message passing, CSR adjacency, and `moonpgq` bridge laws proved in `src/laws` (`moon prove src/laws`) and cross-checked against PyTorch (`scripts/verify_gl_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
