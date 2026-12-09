import dgl.function as fn
import torch
import torch.nn.functional as F
from dgl.nn.pytorch import edge_softmax
from dgllife.model.model_zoo.mlp_predictor import MLPPredictor
from dgllife.model.readout.weighted_sum_and_max import WeightedSumAndMax
from torch import nn


class GraphConv(nn.Module):
    """Sum-aggregation graph convolution; the weight is applied before message passing."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, g, x):
        with g.local_scope():
            g.srcdata["h"] = x @ self.weight
            g.update_all(fn.copy_u("h", "m"), fn.sum("m", "h"))
            return F.relu(g.dstdata["h"] + self.bias)

    def edge_attention(self, g, x):
        """Edge scores used by TWP as the topology term."""
        with g.local_scope():
            g.ndata["h"] = x @ self.weight
            g.apply_edges(lambda e: {"e": (e.src["h"] * torch.tanh(e.dst["h"])).sum(1)})
            return edge_softmax(g, F.leaky_relu(g.edata["e"], 0.2))


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = GraphConv(in_dim, out_dim)
        self.res = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, g, x):
        return self.bn(self.conv(g, x) + F.relu(self.res(x)))


class GCN(nn.Module):
    """GCN backbone with weighted-sum-and-max readout and an MLP classifier."""

    def __init__(self, in_dim, n_cls, hidden, mlp_hidden, n_layers=2):
        super().__init__()
        dims = [in_dim] + [hidden] * n_layers
        self.layers = nn.ModuleList(GCNLayer(a, b) for a, b in zip(dims, dims[1:]))
        self.readout = WeightedSumAndMax(hidden)
        self.head = MLPPredictor(2 * hidden, mlp_hidden, n_cls, 0.0)

    def forward(self, g, x):
        """Return class logits and the graph embedding fed to the classifier."""
        for layer in self.layers:
            x = layer(g, x)
        emb = self.readout(g, x)
        return self.head(emb), emb

    def edge_attention(self, g, x):
        return self.layers[0].conv.edge_attention(g, x)


def build_model(cfg, stream):
    return GCN(stream.in_dim, stream.n_cls, cfg["hidden"], cfg["mlp_hidden"]).to(cfg["device"])
