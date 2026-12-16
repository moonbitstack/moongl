name = "moonbitstack/moongl"

version = "0.1.0"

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
  "moonbitstack/moondl@0.1.0",
  "moonbitstack/moonjax@0.1.0",
  "moonbitstack/moonvec@0.2.1",
  "moonbitstack/moongraph@0.3.2",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moondask@0.1.2",
  "moonbitstack/moonpgq@0.1.0",
  "moonbitstack/moonopt@0.1.0",
}

source = "src"
