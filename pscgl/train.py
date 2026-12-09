import random
import time

import dgl
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from .data import TaskStream, relabel
from .methods import METHODS
from .model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dgl.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(model, stream, t, split, generator=None):
    model.eval()
    classes, n = stream.learnt(t), len(stream.tasks)
    acc, f1, ys, logits_all = np.zeros(n), np.zeros(n), [], []
    for k in range(t + 1):
        out = [(model(g, x.to(stream.device).float())[0][:, classes].cpu(), y.cpu())
               for g, x, y, _ in stream.loader(getattr(stream, split)[k], generator=generator)]
        logits, y = torch.cat([o for o, _ in out]), torch.cat([y for _, y in out])
        y, pred = relabel(y, classes), logits.argmax(1)
        per_cls = [(pred[y == c] == c).sum().item() / (y == c).sum().item() for c in y.unique()]
        acc[k] = sum(per_cls) / len(per_cls)
        f1[k] = f1_score(y, pred, average="weighted")
        ys.append(y)
        logits_all.append(logits)
    probs = torch.softmax(torch.cat(logits_all), 1)
    auc = roc_auc_score(torch.cat(ys), probs, multi_class="ovr") if t > 0 else np.nan
    return acc, f1, auc


def summarize(acc, f1, auc):
    forget = acc[-1, :-1] - acc.diagonal()[:-1]
    return {"AP": acc[-1].mean(), "AF": forget.mean(), "AF1": f1[-1].mean(), "AUC": auc[-1]}


def run(cfg, seed):
    set_seed(seed)
    stream = TaskStream(cfg, joint=cfg["method"] == "joint")
    method = METHODS[cfg["method"]](build_model(cfg, stream), stream, cfg)
    n = len(stream.tasks)
    scores = {s: [np.zeros((n, n)), np.zeros((n, n)), np.full(n, np.nan)] for s in ("val", "test")}
    for t in range(n):
        method.begin_task(t)
        start = time.perf_counter()
        for _ in range(cfg["epochs"]):
            method.train_epoch(t)
        train_ms = (time.perf_counter() - start) * 1000
        # the original evaluates val only; a separate generator keeps its RNG stream for test
        for split, gen in (("val", None), ("test", torch.Generator())):
            acc, f1, auc = scores[split]
            acc[t], f1[t], auc[t] = evaluate(method.model, stream, t, split, gen)
        method.end_task(t)
    result = {s: summarize(*v) for s, v in scores.items()}
    result.update(last_task_ms=train_ms, acc_matrix=scores["val"][0].tolist())
    if hasattr(method, "buffer_mb"):
        result["buffer_mb"] = method.buffer_mb()
    return result
