import os
import subprocess
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from blant_predict import BLANT_METHOD, BlantError, blant_available, blant_score_matrix
from predict import METHODS, evaluate, parse_edgelist, predict_edges

BLANT_DIR = os.environ.get("BLANT_DIR", "/blant")
BLANT_TIMEOUT = int(os.environ.get("BLANT_TIMEOUT", "120"))
# BLANT output modes: f=graphlet frequency, i=graphlet index, o=orbit counts
BLANT_MODES = {"f", "i", "o"}
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="BLANT API", version="0.1.0")


class EdgeList(BaseModel):
    edgelist: str = Field(..., description="Lines of 'u v'")


class PredictRequest(EdgeList):
    method: str = "graphlet_l3"
    top: int = Field(20, ge=1, le=500)


class EvalRequest(EdgeList):
    holdout: float = Field(0.1, gt=0, lt=0.5)
    seed: int = 0
    top: int = Field(100, ge=1, le=5000)
    include_blant: bool = True


class BlantRequest(EdgeList):
    k: int = Field(4, ge=3, le=6)
    n: int = Field(100000, ge=1, le=5_000_000)
    mode: str = "f"
    sampling: str = "NBE"


def _parse(text):
    try:
        return parse_edgelist(text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/health")
def health():
    binary = Path(BLANT_DIR) / "blant"
    methods = METHODS + ([BLANT_METHOD] if binary.exists() else [])
    return {"status": "ok", "blant_available": binary.exists(), "methods": methods}


@app.post("/api/blant")
def run_blant(req: BlantRequest):
    """Run BLANT on the uploaded network and return its raw output."""
    if req.mode not in BLANT_MODES:
        raise HTTPException(400, f"mode must be one of {sorted(BLANT_MODES)}")
    if req.sampling not in {"NBE", "MCMC", "EBE", "RES", "AR"}:
        raise HTTPException(400, "Unsupported sampling method.")
    binary = Path(BLANT_DIR) / "blant"
    if not binary.exists():
        raise HTTPException(503, "BLANT binary not found; run inside the Docker image.")
    with tempfile.NamedTemporaryFile("w", suffix=".el", delete=False) as f:
        f.write(req.edgelist)
        path = f.name
    try:
        cmd = [str(binary), "-s", req.sampling, f"-m{req.mode}",
               "-n", str(req.n), "-k", str(req.k), path]
        proc = subprocess.run(cmd, cwd=BLANT_DIR, capture_output=True,
                              text=True, timeout=BLANT_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, f"BLANT exceeded {BLANT_TIMEOUT}s. Lower n or k.")
    finally:
        os.unlink(path)
    if proc.returncode != 0:
        raise HTTPException(500, proc.stderr[-500:] or "BLANT failed.")
    lines = proc.stdout.splitlines()
    return {"command": " ".join(cmd[:-1]) + " <network>", "lines": len(lines),
            "output": "\n".join(lines[:500]), "truncated": len(lines) > 500}


def _blant_matrix(names, A):
    try:
        return blant_score_matrix(names, A, BLANT_DIR, BLANT_TIMEOUT)
    except BlantError as e:
        raise HTTPException(503, str(e))


@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.method not in METHODS + [BLANT_METHOD]:
        raise HTTPException(400, f"method must be one of {METHODS + [BLANT_METHOD]}")
    names, A = _parse(req.edgelist)
    edges = [(names[i], names[j]) for i, j in zip(*A.nonzero()) if i < j]
    S = _blant_matrix(names, A) if req.method == BLANT_METHOD else None
    return {"nodes": names, "edges": edges, "method": req.method,
            "predictions": predict_edges(names, A, req.method, req.top, S=S)}


@app.post("/api/evaluate")
def evaluate_methods(req: EvalRequest):
    names, A = _parse(req.edgelist)
    extra = None
    if req.include_blant and blant_available(BLANT_DIR):
        extra = {BLANT_METHOD: lambda train: _blant_matrix(names, train)}
    return evaluate(A, req.holdout, req.seed, req.top, extra)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
