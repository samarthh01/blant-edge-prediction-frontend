"""BLANT's own edge predictor, run as a subprocess.

Command (from BLANT's blant-predict-example.sh):
    ./blant -p1L -sMCMC -k4 -mp11:11 train.el
Output lines are 'score node1 node2', where score counts length-3 paths
(4-node graphlet orbit pair 11,11). Higher means more likely to be a missing edge.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

BLANT_METHOD = "blant_l3"


class BlantError(RuntimeError):
    pass


def blant_available(blant_dir):
    return (Path(blant_dir) / "blant").exists()


def blant_score_matrix(names, A, blant_dir, timeout=120, k=4):
    """Run BLANT on the edges of A and return an n x n score matrix."""
    binary = Path(blant_dir) / "blant"
    if not binary.exists():
        raise BlantError("BLANT binary not found; run inside the Docker image.")
    iu = np.triu_indices_from(A, k=1)
    keep = A[iu] > 0
    with tempfile.NamedTemporaryFile("w", suffix=".el", delete=False) as f:
        for i, j in zip(iu[0][keep], iu[1][keep]):
            f.write(f"{names[i]} {names[j]}\n")
        path = f.name
    try:
        proc = subprocess.run(
            [str(binary), "-p1L", "-sMCMC", f"-k{k}", "-mp11:11", path],
            cwd=blant_dir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise BlantError(f"BLANT exceeded {timeout}s on this network.")
    finally:
        os.unlink(path)
    if proc.returncode != 0:
        raise BlantError(proc.stderr[-300:] or "BLANT failed.")
    index = {n: i for i, n in enumerate(names)}
    S = np.zeros(A.shape, dtype=np.float32)
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            score = float(parts[0])
        except ValueError:
            continue
        a, b = index.get(parts[1]), index.get(parts[2])
        if a is not None and b is not None:
            S[a, b] = S[b, a] = score
    return S
