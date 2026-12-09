import contextlib
import os
import random
from functools import partial

import dgl
import torch
from dgl.data import TUDataset
from dgllife.data import PubChemBioAssayAromaticity
from dgllife.utils import CanonicalAtomFeaturizer, smiles_to_bigraph
from torch.utils.data import DataLoader

MIN_GRAPHS_PER_CLASS = 4  # CGLB protocol: drop classes with fewer graphs
FRACTIONS = (0.8, 0.1, 0.1)  # train / val / test, per class


def load_graphs(name, root):
    """Return graphs, integer labels, node feature key, and whether features are binary."""
    root = os.path.abspath(root)
    os.makedirs(root, exist_ok=True)
    os.environ.setdefault("DGL_DOWNLOAD_DIR", root)
    if name == "enzymes":
        ds = TUDataset("ENZYMES", raw_dir=root)
        return ds.graph_lists, ds.graph_labels.view(-1), "node_attr", False
    if name == "aromaticity":
        path = os.path.join(root, "pubchem_aromaticity_dglgraph.bin")
        if not os.path.exists(path):  # dgllife featurises the PubChem CSV and caches it here
            with contextlib.chdir(root):
                PubChemBioAssayAromaticity(
                    smiles_to_graph=partial(smiles_to_bigraph, add_self_loop=True),
                    node_featurizer=CanonicalAtomFeaturizer())
        graphs, extra = dgl.load_graphs(path)
        return graphs, extra["labels"].view(-1).long(), "h", True
    raise ValueError(f"unknown dataset {name}")


def relabel(y, classes):
    """Map class ids in `y` to their positions in `classes`."""
    return (y[:, None] == torch.tensor(classes, device=y.device)).long().argmax(1)


def split(ids):
    n = len(ids)
    n_val, n_test = (max(1, int(n * f)) for f in FRACTIONS[1:])
    n_train = n - n_val - n_test
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


class TaskStream:
    """A graph classification dataset split into class-incremental tasks."""

    def __init__(self, cfg, joint=False):
        graphs, self.labels, self.feat_key, self.binary = load_graphs(
            cfg["dataset"], cfg["data_dir"])
        self.graphs = list(graphs)  # replay sparsifies buffer graphs in place
        self.self_loop = cfg["dataset"] == "enzymes"
        self.batch_size, self.device = cfg["batch_size"], cfg["device"]
        self.n_cls = int(self.labels.max()) + 1
        self.in_dim = self.graphs[0].ndata[self.feat_key].shape[1]

        counts = torch.bincount(self.labels, minlength=self.n_cls)
        classes = [c for c in range(self.n_cls) if counts[c] >= MIN_GRAPHS_PER_CLASS]
        k = cfg["n_cls_per_task"]
        self.tasks = [classes[i:i + k] for i in range(0, len(classes) - k + 1, k)]
        by_cls = {c: (self.labels == c).nonzero().view(-1).tolist() for c in classes}

        self.train, self.val, self.test = [], [], []
        for t, task in enumerate(self.tasks):
            # as in the paper's code: joint reshuffles seen classes, so train overlaps earlier val
            seen = self.learnt(t) if joint else task
            parts = [[], [], []]
            for c in seen:
                random.shuffle(by_cls[c])
                for part, ids in zip(parts, split(by_cls[c])):
                    part.extend(ids)
            for store, part in zip((self.train, self.val, self.test), parts):
                store.append(part)

    def learnt(self, t):
        return sum(self.tasks[:t + 1], [])

    def collate(self, ids):
        graphs = [self.graphs[i] for i in ids]
        if self.self_loop:
            graphs = [dgl.add_self_loop(g) for g in graphs]
        g = dgl.batch(graphs)
        x = g.ndata.pop(self.feat_key)
        return g.to(self.device), x, self.labels[ids].to(self.device), ids

    def loader(self, ids, shuffle=False, batch_size=None, generator=None):
        """Batches of (graph, node features on CPU, labels, graph ids)."""
        return DataLoader(ids, batch_size=batch_size or self.batch_size, shuffle=shuffle,
                          collate_fn=self.collate, generator=generator)
