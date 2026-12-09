"""PSCGL components: feature perturbation, buffer sampling, motif-based sparsification."""
import random
import sys
from collections import defaultdict

import dgl
import torch


def perturb(x, noise, binary):
    """Flip binary features with probability `noise`, or add N(0, noise^2) to non-zero ones."""
    if binary:
        flip = torch.bernoulli(torch.full(x.shape, noise, device=x.device))
        return torch.where(flip == 1, 1 - x, x)
    return x + torch.randn(x.shape, device=x.device) * noise * (x != 0).float()


def class_probs(model, g, x, classes):
    e = model(g, x.float())[0][:, classes].exp()  # softmax written out, as in the paper's code
    return e / e.sum(1, keepdim=True)


@torch.no_grad()
def sample_buffer(kind, model, stream, t, cfg):
    """Pick `budget` graphs per class of task t: random, most confident (mc) or PSCGL."""
    budget, by_cls = cfg["budget"], defaultdict(list)
    if kind == "random":
        for i in stream.train[t]:
            by_cls[int(stream.labels[i])].append(i)
        return [i for ids in by_cls.values()
                for i in (random.sample(ids, budget) if len(ids) > budget else ids)]

    model.eval()
    classes, n = stream.tasks[t], cfg["n_perturb"]
    for g, x, y, ids in stream.loader(stream.train[t], shuffle=True):
        x = x.to(stream.device)  # noise is drawn on the device, as in the paper's code
        if kind == "mc":
            p = class_probs(model, g, x, classes)
        else:
            noise = cfg["sample_noise"]  # PSCGL: mean confidence over perturbations
            p = sum(class_probs(model, g, perturb(x, noise, stream.binary), classes)
                    for _ in range(n)) / n
        for conf, label, i in zip(p.max(1).values.tolist(), y.tolist(), ids):
            by_cls[label].append((conf, i))

    picked = []
    for pairs in by_cls.values():
        pairs = sorted(pairs, key=lambda p: p[0], reverse=True)
        step = len(pairs) // budget
        if kind == "mc":
            pairs = pairs[:budget]
        elif step == 1:
            pairs = pairs[:budget // 2] + pairs[-(budget // 2):]
        elif step > 1:  # spread evenly over the confidence ranking
            pairs = pairs[::step][:budget]
        picked += [i for _, i in pairs]
    return picked


def triangle_counts(g):
    """Number of triangles each node takes part in (nodes in no triangle are absent)."""
    src, dst = g.edges()
    edges = set(zip(src.tolist(), dst.tolist()))
    counts = {}
    for v in range(g.num_nodes()):
        nbrs = g.successors(v).tolist()
        for i, a in enumerate(nbrs):
            for b in nbrs[i + 1:]:
                if (a, b) in edges:
                    for u in (v, a, b):
                        counts[u] = counts.get(u, 0) + 1
    return counts


def sparsify(g, r):
    """Keep the int(n * (1 - r)) nodes that take part in the most triangles."""
    # as in the paper's code, nodes in no triangle are never kept
    counts = triangle_counts(g)
    keep = sorted(counts, key=counts.get)[-max(1, int(g.num_nodes() * (1 - r))):]
    mask = torch.zeros(g.num_nodes(), dtype=torch.bool)
    mask[keep] = True
    return dgl.node_subgraph(g, mask, store_ids=False)


def graph_bytes(g):
    """Bytes held by a graph's feature tensors, as reported in Table VII."""
    tensors = [g.ndata[k] for k in g.ndata] + [g.edata[k] for k in g.edata]
    return sys.getsizeof(g) + sum(sys.getsizeof(v) + v.element_size() * v.nelement()
                                  for v in tensors)
