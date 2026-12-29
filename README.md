<p>
  <img src="docs/assets/logo.svg" width="72" alt="moongl ring chain mark">
</p>

# moongl

[Overview](https://moonbitstack.github.io/moongl/) · [Guide](https://moonbitstack.github.io/moongl/guide.html) · [Lab](https://moonbitstack.github.io/moongl/lab.html) · [API](https://moonbitstack.github.io/moongl/api.html) · [mooncakes](https://mooncakes.io/docs/moonbitstack/moongl)

Graph Neural Network framework in MoonBit over `moondl` and `moonjax`: CSR/COO `GraphData`, `HeteroGraphData`, `HypergraphData`, `TemporalGraph`, `GeomGraph`, `BatchGraph` (`@moondata/pipe.Collate`), `from_pgq` & `from_relational` (`@moondata/dataset.RelationalDataset` with `cutoff_time`), `LaplacianPE`/`RandomWalkSE`, differentiable sparse `MessagePassing` (`scatter_add`/`scatter_mean`/`scatter_max`/`scatter_softmax`/`scatter_max_diff`/`PnaAggregator`), `NeighborSampler`/`GraphSaintSampler`/`ClusterGcnSampler`/`NegativeEdgeSampler`/`GraphEpisodicSampler`, full GNN zoo (`GCN`/`Cheb`/`SGC`/`APPNP`/`GCNII`/`SAGE`/`GAT`/`GATv2`/`GIN`/`GINE`/`EdgeConv`/`PNAConv`/`HypergraphConv`/`RGCN`/`HGT`/`GPS`/`EGNN`/`PaiNN`/`TGNMemory`), KG scorers (`TransE`/`RotatE`/`DistMult`/`ComplEx`), pooling (`global_*_pool`/`TopKPool`/`SagPool`/`DiffPool`), `GnnExplainer`, `GraphLayer` (`@moondl/module.Module`), and `auto` (`AutoGraphFeat`/`tune_gnn_tpe_asha`/`GraphEnsemble`/few-shot meta-learning).

## Architecture

| Package | Responsibility |
| :---: | :---: |
| `data` | `GraphData`, `HeteroGraphData`, `HypergraphData`, `TemporalGraph`, `GeomGraph`, `BatchGraph`, `GraphDataset`, `from_pgq`, `from_relational`, `laplacian_pe`, `random_walk_se`, `link_mrr`/`link_hits_at_k` |
| `mp` | `MessagePassing`, `scatter_add`, `scatter_mean`, `scatter_max`, `scatter_softmax` (`custom_vjp`), `scatter_max_diff` (`custom_vjp`), `PnaAggregator` |
| `sample` | `NeighborSampler`, `GraphSaintSampler`, `ClusterGcnSampler`, `NegativeEdgeSampler`, `GraphEpisodicSampler`, `cluster_gcn_partition` |
| `nn` | `GraphLayer`, `GcnConv`, `ChebConv`, `SgcConv`, `AppnpConv`, `Gcn2Conv`, `SageConv`, `GatConv`, `GatV2Conv`, `GinConv`, `GineConv`, `EdgeConv`, `PnaConv`, `HypergraphConv`, `JumpingKnowledge`, `RgcnConv`, `HgtConv`, `GpsLayer`, `EgnnConv`, `PaiNnLayer`, `TgnMemory`, KG scorers, pooling & `GnnExplainer` |
| `auto` | `AutoGraphFeat`, `GnnSpace`, `tune_gin_eps_pso`, `tune_gnn_tpe_asha`, `GraphEnsemble`, `proto_gnn_logits`, `maml_gnn_adapt` |
| `laws` | Formally proved CSR, self-loop, fanout, cluster, BatchGraph, hyperedge and EGNN dimension invariants (`moon prove`) |

## Quick Start

```mbt
test "readme quick start" {
  let x = @moongl.Tensor::ones([3, 2])
  let g = @moongl.GraphData::new(3, [0, 1], [1, 2], x)
  let gcn = @moongl.GcnConv::new(2, 2)
  let out = @moongl.MessagePassing::propagate(gcn, g, x)
  assert_eq(out.shape(), [3, 2])
}
```

## Consistency

| Operator | Reference | Max Error |
| :---: | :---: | :---: |
| `GcnConv`, `GcnConv` grad, `SageConv`, `GinConv` | 64-bit dense reference | `< 1e-9` |
| `scatter_softmax` forward & `custom_vjp` grad | Dense masked softmax | `< 1e-12` |
| `EgnnConv` $E(3)$ invariance & equivariance | Exact 3D rotation + translation | `< 1e-10` |

## Conformance

- Graph CSR, batch conservation, hyperedge, and `EGNN` invariants proved in `src/laws` (`moon prove src/laws`) and numerically verified against a 64-bit dense reference (`scripts/verify_gl_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
