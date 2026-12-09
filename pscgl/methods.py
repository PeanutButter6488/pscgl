"""Continual learning strategies. The baselines follow the CGLB implementations."""
import copy
from functools import partial

import numpy as np
import quadprog
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.optim import Adam

from .data import relabel
from .model import build_model
from .pscgl import graph_bytes, perturb, sample_buffer, sparsify


def balanced_ce(logits, y, classes, rows=None):
    """Cross-entropy over `classes`, each class weighted by 1 / its count in `y`."""
    counts = (y[:, None] == torch.tensor(classes, device=y.device)).sum(0)
    logits, target = logits[:, classes], relabel(y, classes)
    if rows is not None:  # weights still count every graph in y, as in CGLB's GEM
        logits, target = logits[rows], target[rows]
    return F.cross_entropy(logits, target, weight=1. / counts.clamp(min=1))


class Finetune:
    """Train on each new task in turn (lower bound)."""

    def __init__(self, model, stream, cfg):
        self.model, self.stream, self.cfg = model, stream, cfg
        self.opt = Adam(model.parameters(), lr=cfg["lr"])

    def forward(self, g, x, model=None):
        return (model or self.model)(g, x.to(self.stream.device).float())

    def full_batch(self, t, shuffle=True):
        ids = self.stream.train[t]
        return next(iter(self.stream.loader(ids, shuffle=shuffle, batch_size=len(ids))))

    def begin_task(self, t):
        self.loader = self.stream.loader(self.stream.train[t], shuffle=True)

    def train_epoch(self, t):
        self.model.train()
        for g, x, y, _ in self.loader:
            loss = self.loss(g, x, y, t)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def loss(self, g, x, y, t):
        return balanced_ce(self.forward(g, x)[0], y, self.stream.learnt(t))

    def end_task(self, t):
        pass


class Joint(Finetune):
    """Retrain from scratch on all classes seen so far (upper bound)."""

    def begin_task(self, t):
        self.model = build_model(self.cfg, self.stream)
        self.opt = Adam(self.model.parameters(), lr=self.cfg["lr"])
        super().begin_task(t)


class EWC(Finetune):
    """Quadratic penalty on parameter drift, weighted by squared loss gradients."""

    def __init__(self, model, stream, cfg):
        super().__init__(model, stream, cfg)
        self.anchors = []  # (importance, parameters after a past task)

    def anchor(self, importance):
        self.anchors.append((importance, [p.detach().clone() for p in self.model.parameters()]))

    def penalty(self, loss):
        for importance, ref in self.anchors:
            for w, p, q in zip(importance, self.model.parameters(), ref):
                loss = loss + (w * (p - q).pow(2)).sum()
        return loss

    def old_task_grads(self, t):
        self.model.train()
        self.opt.zero_grad()
        g, x, y, _ = self.full_batch(t - 1)
        Finetune.loss(self, g, x, y, t - 1).backward()
        return g, x, [p.grad.pow(2) for p in self.model.parameters()]

    def importance(self, t):
        return [self.cfg["ewc"]["memory_strength"] * f for f in self.old_task_grads(t)[2]]

    def begin_task(self, t):
        super().begin_task(t)
        if t > 0:
            self.anchor(self.importance(t))

    def loss(self, g, x, y, t):
        return self.penalty(super().loss(g, x, y, t))


class MAS(EWC):
    """Importance from the gradient of the squared output norm on previous-task classes."""

    def __init__(self, model, stream, cfg):
        super().__init__(model, stream, cfg)
        self.n_seen = 0

    def importance(self, t):
        self.model.train()
        g, x, y, _ = self.full_batch(t)  # CGLB uses the new task's graphs here
        self.model.zero_grad()
        self.forward(g, x)[0][:, self.stream.tasks[t - 1]].pow(2).mean().backward()
        new, n = [p.grad.pow(2) for p in self.model.parameters()], len(y)
        if self.n_seen:
            new = [(f * self.n_seen + nf * n) / (self.n_seen + n)
                   for f, nf in zip(self.fisher, new)]
        self.fisher, self.n_seen = new, self.n_seen + n
        self.anchors = []  # a single anchor that holds the running importance
        return [self.cfg["mas"]["memory_strength"] * f for f in self.fisher]


class TWP(EWC):
    """Topology-aware weight preserving: loss and edge-attention sensitivities."""

    def importance(self, t):
        g, x, f_loss = self.old_task_grads(t)
        self.model.edge_attention(g, x.to(self.stream.device).float()).norm().backward()
        f_att = [p.grad.pow(2) for p in self.model.parameters()]  # accumulated on f_loss's grads
        c = self.cfg["twp"]
        return [c["lambda_l"] * a + c["lambda_t"] * b for a, b in zip(f_loss, f_att)]

    def train_epoch(self, t):
        # As in CGLB: the task loss is back-propagated twice and gradients are never reset.
        # CGLB's beta term uses detached gradients, so it changes no gradient and is left out.
        self.model.train()
        for g, x, y, _ in self.loader:
            loss = Finetune.loss(self, g, x, y, t)
            loss.backward(retain_graph=True)
            self.penalty(loss).backward()
            self.opt.step()


class GEM(Finetune):
    """Project gradients that would increase the loss on stored graphs of old tasks."""

    def __init__(self, model, stream, cfg):
        super().__init__(model, stream, cfg)
        self.memory = []
        n_params = sum(p.numel() for p in model.parameters())
        self.old_grads = torch.zeros(n_params, len(stream.tasks), device=stream.device)

    def flat_grad(self):
        return parameters_to_vector(p.grad for p in self.model.parameters())

    def begin_task(self, t):
        super().begin_task(t)
        n, m = len(self.stream.train[t]), self.cfg["gem"]["n_memories"]
        self.memory.append(np.random.choice(n, min(m, n), replace=False))

    def train_epoch(self, t):
        c = self.cfg["gem"]
        for k in range(t):  # computed before model.train(), as in CGLB
            self.model.zero_grad()
            g, x, y, _ = self.full_batch(k, shuffle=False)
            logits = self.forward(g, x)[0]
            balanced_ce(logits, y, self.stream.learnt(k), self.memory[k]).backward()
            self.old_grads[:, k] = self.flat_grad()
        self.model.train()
        for g, x, y, _ in self.loader:
            loss = self.loss(g, x, y, t)
            self.opt.zero_grad()
            loss.backward()
            if t > 0:
                grad, old = self.flat_grad(), self.old_grads[:, :t]
                if (torch.mm(grad[None], old) < 0).any():
                    grads = [p.grad for p in self.model.parameters()]
                    vector_to_parameters(project(grad, old, c["memory_strength"]), grads)
            self.opt.step()


def project(grad, old, margin, eps=1e-3):
    """Closest gradient with dot product >= margin to every old-task gradient (GEM dual QP)."""
    mem, g = old.t().double().cpu().numpy(), grad.double().cpu().numpy()
    P = mem @ mem.T
    P = 0.5 * (P + P.T) + np.eye(len(mem)) * eps
    v = quadprog.solve_qp(P, -(mem @ g), np.eye(len(mem)), np.zeros(len(mem)) + margin)[0]
    return torch.tensor(v @ mem + g, dtype=torch.float32, device=grad.device)


class LwF(Finetune):
    """Distil the previous model's logits on old classes."""

    def end_task(self, t):
        self.prev = copy.deepcopy(self.model).eval()

    def loss(self, g, x, y, t):
        logits = self.forward(g, x)[0]
        loss = balanced_ce(logits, y, self.stream.tasks[t])  # current classes only, as in CGLB
        if t > 0:
            with torch.no_grad():
                target = self.forward(g, x, self.prev)[0]
            T, lam = self.cfg["lwf"]["T"], self.cfg["lwf"]["lambda_dist"]
            for old in self.stream.tasks[:t]:
                soft = torch.softmax(target[:, old] / T, -1)
                log_p = torch.log_softmax(logits[:, old] / T, -1)
                loss = loss + lam * -torch.mean(torch.sum(log_p * soft, -1), 0)
        return loss


class Replay(Finetune):
    """Experience replay with a class-balanced buffer (Random, MC and PSCGL)."""

    def __init__(self, model, stream, cfg, sampler):
        super().__init__(model, stream, cfg)
        self.sampler, self.buffer = sampler, []
        self.alpha = cfg["alpha"] if sampler == "pscgl" else 0.0
        self.original = list(stream.graphs)

    def begin_task(self, t):
        ids, graphs, r = self.stream.train[t], self.stream.graphs, self.cfg["r"]
        if self.buffer:
            if (len(ids) + len(self.buffer)) % self.stream.batch_size == 1:
                self.buffer.append(self.buffer[0])  # no final batch of one graph (BatchNorm)
            if r > 0:  # sparsify each stored graph once
                for i in {i for i in self.buffer if graphs[i] is self.original[i]}:
                    graphs[i] = sparsify(graphs[i], r)
        self.loader = self.stream.loader(self.buffer + ids, shuffle=True)

    def loss(self, g, x, y, t):
        logits, emb = self.forward(g, x)
        loss = balanced_ce(logits, y, self.stream.learnt(t))
        if self.alpha > 0:  # consistency between clean and perturbed graph embeddings
            # x is still on CPU, so the noise is drawn there, as in the paper's code
            self.model.eval()
            emb_p = self.forward(g, perturb(x, self.cfg["noise"], self.stream.binary))[1]
            self.model.train()
            loss = loss + self.alpha * F.mse_loss(F.normalize(emb), F.normalize(emb_p))
        return loss

    def end_task(self, t):
        if t < len(self.stream.tasks) - 1:
            self.buffer += sample_buffer(self.sampler, self.model, self.stream, t, self.cfg)

    def buffer_mb(self):
        """Buffer size in MB before and after sparsification."""
        return [sum(graph_bytes(gs[i]) for i in set(self.buffer)) / 2 ** 20
                for gs in (self.original, self.stream.graphs)]


METHODS = {
    "finetune": Finetune, "joint": Joint, "ewc": EWC, "mas": MAS,
    "gem": GEM, "lwf": LwF, "twp": TWP,
    "random": partial(Replay, sampler="random"),
    "mc": partial(Replay, sampler="mc"),
    "pscgl": partial(Replay, sampler="pscgl"),
}
