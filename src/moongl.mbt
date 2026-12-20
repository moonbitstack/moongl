///|
pub using @spec {type Tensor}

///|
pub using @data {
  batch_graph_collate,
  from_pgq,
  from_relational,
  laplacian_pe,
  link_hits_at_k,
  link_mrr,
  random_walk_se,
  type BatchGraph,
  type GeomGraph,
  type GraphData,
  type GraphDataset,
  type HeteroGraphData,
  type HypergraphData,
  type TemporalGraph,
}

///|
pub using @mp {
  scatter_add,
  scatter_max,
  scatter_max_diff,
  scatter_mean,
  scatter_softmax,
  type PnaAggregator,
  trait MessagePassing,
}

///|
pub using @sample {
  cluster_gcn_partition,
  type ClusterGcnSampler,
  type GraphEpisode,
  type GraphEpisodicSampler,
  type GraphSaintSampler,
  type NegativeEdgeSampler,
  type NeighborSampler,
  type SaintSubgraph,
}

///|
pub using @nn {
  complex_score,
  distmult_score,
  global_add_pool,
  global_max_pool,
  global_mean_pool,
  rotate_score,
  transe_score,
  type AppnpConv,
  type ChebConv,
  type DiffPool,
  type EdgeConv,
  type EgnnConv,
  type GatConv,
  type GatV2Conv,
  type Gcn2Conv,
  type GcnConv,
  type GinConv,
  type GineConv,
  type GnnExplainer,
  type GpsLayer,
  type GraphLayer,
  type HgtConv,
  type HypergraphConv,
  type JkMode,
  type JumpingKnowledge,
  type PaiNnLayer,
  type PnaConv,
  type PoolResult,
  type RgcnConv,
  type SageConv,
  type SagPool,
  type SgcConv,
  type TgnMemory,
  type TopKPool,
}

///|
pub using @auto {
  maml_gnn_adapt,
  proto_gnn_logits,
  tune_gin_eps_pso,
  tune_gnn_tpe_asha,
  type AutoGlResult,
  type AutoGraphFeat,
  type GnnSpace,
  type GraphEnsemble,
}
