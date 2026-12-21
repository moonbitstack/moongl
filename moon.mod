name = "moonbitstack/moongl"

version = "0.2.2"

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
  "moonbitstack/moondask@0.1.5",
  "moonbitstack/moondata@0.3.1",
  "moonbitstack/moondl@0.2.2",
  "moonbitstack/moongraph@0.3.6",
  "moonbitstack/moonjax@0.2.1",
  "moonbitstack/moonopt@0.2.1",
  "moonbitstack/moonpgq@0.1.3",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonstat@0.2.1",
  "moonbitstack/moonvec@0.2.4",
}

source = "src"
