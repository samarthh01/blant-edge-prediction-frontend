import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
from predict import METHODS, evaluate, parse_edgelist, predict_edges


def block_model(n=200, blocks=4, p_in=0.15, p_out=0.01, seed=1):
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if i % blocks == j % blocks else p_out
            if rng.random() < p:
                lines.append(f"n{i} n{j}")
    return "\n".join(lines)


def test_parse_skips_comments_and_self_loops():
    names, A = parse_edgelist("# c\na b\nb c\nc d\nd d\na b\n")
    assert names == ["a", "b", "c", "d"] and A.sum() == 6


def test_predictions_exclude_existing_edges():
    names, A = parse_edgelist(block_model())
    existing = {frozenset((names[i], names[j])) for i, j in zip(*A.nonzero())}
    for m in METHODS:
        for p in predict_edges(names, A, m, top=10):
            assert frozenset((p["source"], p["target"])) not in existing


def test_methods_beat_random_on_community_graph():
    _, A = parse_edgelist(block_model())
    auc = evaluate(A, 0.1, seed=0)["auc"]
    assert all(v > 0.55 for v in auc.values())
    assert auc["graphlet_l3"] > auc["common_neighbors"]
