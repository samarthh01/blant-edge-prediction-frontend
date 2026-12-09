import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
from fastapi.testclient import TestClient
from main import app
from test_predict import block_model

c = TestClient(app)


def test_health():
    assert c.get("/api/health").json()["status"] == "ok"


def test_predict_endpoint():
    r = c.post("/api/predict", json={"edgelist": "a b\nb c\nc d\nd a\na c", "method": "graphlet_l3", "top": 3})
    assert r.status_code == 200
    p = r.json()["predictions"]
    assert {p[0]["source"], p[0]["target"]} == {"b", "d"}


def test_bad_method_and_bad_input():
    assert c.post("/api/predict", json={"edgelist": "a b\nb c\nc d", "method": "x"}).status_code == 400
    assert c.post("/api/predict", json={"edgelist": "a b"}).status_code == 400


def test_evaluate_endpoint():
    r = c.post("/api/evaluate", json={"edgelist": block_model()})
    assert r.status_code == 200 and r.json()["auc"]["graphlet_l3"] > 0.7


def test_blant_unavailable_outside_docker():
    r = c.post("/api/blant", json={"edgelist": "a b\nb c\nc d\nd a"})
    assert r.status_code in (200, 503)


def test_blant_method_unavailable_is_clean_error(monkeypatch):
    import main
    monkeypatch.setattr(main, "BLANT_DIR", "/nonexistent")
    r = c.post("/api/predict", json={"edgelist": "a b\nb c\nc d\nd a\na c", "method": "blant_l3"})
    assert r.status_code == 503
