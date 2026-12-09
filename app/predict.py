"""Edge prediction on an undirected network. Pure numpy, no BLANT needed.

Methods
  common_neighbors  paths of length 2 between u and v
  jaccard           common neighbors / union of neighborhoods
  adamic_adar       common neighbors weighted by 1/log(degree)
  graphlet_l3       paths of length 3 (the 4-node graphlets that a new edge
                    u-v would close), degree-normalized (Kovacs et al. 2019)
"""
import numpy as np

METHODS = ["common_neighbors", "jaccard", "adamic_adar", "graphlet_l3"]
MAX_NODES = 5000


def parse_edgelist(text):
    """Return (names, A). Lines are 'u v [weight]'; '#' starts a comment."""
    index, edges = {}, set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2 or parts[0] == parts[1]:
            continue
        for p in parts[:2]:
            index.setdefault(p, len(index))
        a, b = index[parts[0]], index[parts[1]]
        edges.add((min(a, b), max(a, b)))
    n = len(index)
    if n < 4 or not edges:
        raise ValueError("Edge list needs at least 4 nodes and 1 edge.")
    if n > MAX_NODES:
        raise ValueError(f"Network has {n} nodes; limit is {MAX_NODES}.")
    A = np.zeros((n, n), dtype=np.float32)
    for a, b in edges:
        A[a, b] = A[b, a] = 1.0
    names = sorted(index, key=index.get)
    return names, A


def score_matrix(A, method):
    deg = A.sum(axis=1)
    if method == "common_neighbors":
        return A @ A
    if method == "jaccard":
        cn = A @ A
        union = deg[:, None] + deg[None, :] - cn
        return np.divide(cn, union, out=np.zeros_like(cn), where=union > 0)
    if method == "adamic_adar":
        w = 1.0 / np.log(np.maximum(deg, 2.0))
        return (A * w[None, :]) @ A
    if method == "graphlet_l3":
        p3 = A @ A @ A
        norm = np.sqrt(np.outer(deg, deg))
        return np.divide(p3, norm, out=np.zeros_like(p3), where=norm > 0)
    raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}.")


def predict_edges(names, A, method="graphlet_l3", top=20, S=None):
    """Top-scored non-edges. Pass S to use a precomputed score matrix (e.g. BLANT's)."""
    S = (score_matrix(A, method) if S is None else S).astype(np.float64)
    iu = np.triu_indices_from(S, k=1)
    vals = S[iu]
    vals[A[iu] > 0] = -np.inf  # skip pairs that are already edges
    top = min(top, int((vals > 0).sum()))
    if top == 0:
        return []
    best = np.argpartition(-vals, top - 1)[:top]
    best = best[np.argsort(-vals[best])]
    return [{"source": names[iu[0][i]], "target": names[iu[1][i]],
             "score": round(float(vals[i]), 4)} for i in best]


def _auc(pos, neg):
    neg = np.sort(neg)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float(np.mean((lo + 0.5 * (hi - lo)) / len(neg)))


def evaluate(A, holdout=0.1, seed=0, top=100, extra=None):
    """Hide a fraction of edges, then score each method two ways.

    auc:       hidden edges vs. an equal number of random non-edges
    hits_at_n: how many hidden edges appear in the top-N predicted pairs
               (the same metric as BLANT's blant-predict-example.sh)
    extra:     optional {name: fn(train_matrix) -> score_matrix}, e.g. BLANT.
    """
    rng = np.random.default_rng(seed)
    iu = np.triu_indices_from(A, k=1)
    is_edge = A[iu] > 0
    edge_idx = np.flatnonzero(is_edge)
    non_idx = np.flatnonzero(~is_edge)
    k = max(1, int(len(edge_idx) * holdout))
    hidden = rng.choice(edge_idx, size=k, replace=False)
    negs = rng.choice(non_idx, size=min(k, len(non_idx)), replace=False)
    train = A.copy()
    train[iu[0][hidden], iu[1][hidden]] = 0
    train[iu[1][hidden], iu[0][hidden]] = 0
    train_edge = train[iu] > 0

    scorers = {m: (lambda m=m: score_matrix(train, m)) for m in METHODS}
    for name, fn in (extra or {}).items():
        scorers[name] = lambda fn=fn: fn(train)

    auc, hits = {}, {}
    for name, make in scorers.items():
        S = make()
        pos = S[iu[0][hidden], iu[1][hidden]]
        neg = S[iu[0][negs], iu[1][negs]]
        auc[name] = round(_auc(pos, neg), 4)
        vals = S[iu].astype(np.float64)
        vals[train_edge] = -np.inf
        n = min(top, int((vals > 0).sum()))
        if n == 0:
            hits[name] = 0
            continue
        best = np.argpartition(-vals, n - 1)[:n]
        hits[name] = int(np.isin(best, hidden).sum())
    return {"auc": auc, "hits_at_n": hits, "top_n": top,
            "hidden_edges": int(k), "holdout": holdout, "seed": seed}
