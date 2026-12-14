///|
pub using @jax_spec {type Tensor}

///|
pub using @data {type GraphData, type HeteroGraphData}

///|
pub using @mp {scatter_add, scatter_max, scatter_mean, trait MessagePassing}

///|
pub using @sample {cluster_gcn_partition, type NeighborSampler}

///|
pub using @nn {type GatConv, type GcnConv, type GinConv, type SageConv}
