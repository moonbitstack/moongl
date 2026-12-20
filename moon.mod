name = "moonbitstack/moongl"

version = "0.2.1"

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

description = "Graph Neural Network framework in MoonBit over moondl and moonjax: CSR/COO GraphData, HeteroGraphData, HypergraphData, GeomGraph, differentiable sparse MessagePassing, Neighbor/GraphSAINT/ClusterGCN samplers, full GNN zoo, E(3) equivariant layers, pooling, explainer and auto graph learning."

import {
  "moonbitstack/moondask@0.1.3",
  "moonbitstack/moondata@0.3.0",
  "moonbitstack/moondl@0.2.1",
  "moonbitstack/moongraph@0.3.4",
  "moonbitstack/moonjax@0.2.0",
  "moonbitstack/moonopt@0.2.0",
  "moonbitstack/moonpgq@0.1.2",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonstat@0.2.0",
  "moonbitstack/moonvec@0.2.3",
}

source = "src"
