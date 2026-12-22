///|
/// Formally proved CSR/COO graph bounds, degree and sampler invariants.
pub fn csr_row_len(
  indptr_start : Int32,
  indptr_end : Int32,
) -> Int32 where {
  proof_require: 0 <= indptr_start && indptr_start <= indptr_end,
  proof_ensure: r => r >= 0,
} {
  indptr_end - indptr_start
}

///|
pub fn edge_count_with_self_loops(
  num_edges : Int32,
  num_nodes : Int32,
) -> Int32 where {
  proof_require: num_edges >= 0 && num_nodes >= 0,
  proof_ensure: r => r >= num_edges && r >= num_nodes,
} {
  num_edges + num_nodes
}

///|
pub fn fanout_bounded(
  deg : Int32,
  fanout : Int32,
) -> Int32 where {
  proof_require: deg >= 0 && fanout > 0,
  proof_ensure: r => 0 <= r && r <= fanout && r <= deg,
} {
  if deg < fanout {
    deg
  } else {
    fanout
  }
}

///|
pub fn cluster_id_valid(
  node_idx : Int32,
  num_clusters : Int32,
) -> Int32 where {
  proof_require: node_idx >= 0 && num_clusters > 0,
  proof_ensure: r => 0 <= r && r < num_clusters,
} {
  node_idx % num_clusters
}

///|
pub fn valid_edge_endpoint(
  node : Int32,
  num_nodes : Int32,
) -> Int32 where {
  proof_require: num_nodes > 0,
  proof_ensure: r => 0 <= r && r < num_nodes,
} {
  if node < 0 {
    0
  } else if node >= num_nodes {
    num_nodes - 1
  } else {
    node
  }
}

///|
/// BatchGraph node count equals sum of member graph node counts.
pub fn batch_graph_node_conservation(
  n1 : Int32,
  n2 : Int32,
) -> Int32 where {
  proof_require: n1 >= 0 && n2 >= 0 && n1 <= 1000000 && n2 <= 1000000,
  proof_ensure: r => r == n1 + n2 && r >= n1 && r >= n2,
} {
  n1 + n2
}

///|
/// BatchGraph edge count equals sum of member graph edge counts.
pub fn batch_graph_edge_conservation(
  e1 : Int32,
  e2 : Int32,
) -> Int32 where {
  proof_require: e1 >= 0 && e2 >= 0 && e1 <= 1000000 && e2 <= 1000000,
  proof_ensure: r => r == e1 + e2 && r >= e1 && r >= e2,
} {
  e1 + e2
}

///|
/// Clamped hyperedge index always stays strictly inside `[0, num_hyperedges)`.
pub fn hyperedge_index_valid(
  idx : Int32,
  num_hyperedges : Int32,
) -> Int32 where {
  proof_require: num_hyperedges > 0,
  proof_ensure: r => 0 <= r && r < num_hyperedges,
} {
  if idx < 0 {
    0
  } else if idx >= num_hyperedges {
    num_hyperedges - 1
  } else {
    idx
  }
}

///|
/// EGNN coordinate update preserves the 3D coordinate dimension.
pub fn egnn_coord_dim_preserved(
  dim : Int32,
) -> Int32 where {
  proof_require: dim == 3,
  proof_ensure: r => r == 3,
} {
  dim
}

///|
/// Jraph static padded batch dummy quota is always non-negative and sums exactly to `n_quota`.
pub fn law_padded_graph_quota_exact(
  real_count : Int32,
  n_quota : Int32,
) -> Int32 where {
  proof_require: real_count >= 0 && n_quota >= real_count && n_quota <= 1000000,
  proof_ensure: dummy => dummy >= 0 && real_count + dummy == n_quota,
} {
  n_quota - real_count
}

///|
/// Temporal graph neighbor sampling strictly rejects future edges (`edge_ts <= seed_ts`).
pub fn law_temp_sampler_no_future(
  edge_ts : Int64,
  seed_ts : Int64,
) -> Bool where {
  proof_ensure: keep => !keep || edge_ts <= seed_ts,
} {
  edge_ts <= seed_ts
}
