"""Generate PyTorch 2.11.0 reference values for ai/moongl differential tests."""
import json
import torch

# 4-node graph: edges (0->1, 1->0, 1->2, 2->1, 2->3, 3->2) + self-loops
n = 4
edges = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]
adj = torch.eye(n, dtype=torch.float64)
for u, v in edges:
    adj[v, u] = 1.0  # row v aggregates from col u

deg = adj.sum(dim=1)
d_inv_sqrt = torch.pow(deg, -0.5)
norm_adj = d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)

x = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, -1.0],
], dtype=torch.float64)
w = torch.tensor([[0.5, -0.5], [1.0, 0.5]], dtype=torch.float64, requires_grad=True)
gcn_out = norm_adj @ (x @ w)
gcn_out.sum().backward()
gcn_grad_w = w.grad.clone()

# SAGE (mean neighbor + self)
adj_no_loop = torch.zeros((n, n), dtype=torch.float64)
for u, v in edges:
    adj_no_loop[v, u] = 1.0
nbr_mean = adj_no_loop / adj_no_loop.sum(dim=1, keepdim=True) @ x
w_self = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
w_nbr = torch.tensor([[0.5, 0.5], [-0.5, 0.5]], dtype=torch.float64)
sage_out = x @ w_self + nbr_mean @ w_nbr

# GIN ( (1 + eps) * x + sum_nbr(x) ) @ W
gin_sum = (1.0 + 0.1) * x + adj_no_loop @ x
gin_out = gin_sum @ w_self

print(json.dumps({
    "gcn_out": gcn_out.detach().flatten().tolist(),
    "gcn_grad_w": gcn_grad_w.flatten().tolist(),
    "sage_out": sage_out.flatten().tolist(),
    "gin_out": gin_out.flatten().tolist(),
}, indent=2))
