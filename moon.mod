name = "moonbitstack/moongl"

version = "0.0.2"

readme = "README.md"

repository = "https://github.com/moonbitstack/moongl"

license = "Apache-2.0"

keywords = [
  "gnn",
  "graph-neural-network",
  "gcn",
  "gat",
  "graphsage",
  "gin",
  "message-passing",
  "moonbit",
]

description = "Graph Neural Network framework in MoonBit over moondl and moonjax: CSR/COO GraphData, differentiable sparse MessagePassing, Neighbor/GraphSAINT/ClusterGCN samplers, and GCN/GAT/SAGE/GIN/RGCN layers."

import {
  "moonbitstack/moondl@0.0.1",
  "moonbitstack/moonjax@0.0.1",
  "moonbitstack/moonvec@0.2.0",
  "moonbitstack/moongraph@0.3.1",
  "moonbitstack/moonrand@0.2.2",
  "moonbitstack/moondask@0.1.0",
  "moonbitstack/moonpgq@0.0.1",
  "moonbitstack/moonopt@0.0.1",
}

source = "src"
