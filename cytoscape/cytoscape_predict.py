"""Predict missing edges for the network open in Cytoscape Desktop.

Needs Cytoscape running (cyREST on localhost:1234) and the BLANT API running.
    pip install py4cytoscape requests
    python cytoscape_predict.py [--api http://localhost:8000] [--method blant_l3] [--top 20]
Predicted pairs are added to the open network as edges with interaction "predicted".
"""
import argparse
import re

import py4cytoscape as p4c
import requests

PATTERN = re.compile(r"^(.*) \(.*\) (.*)$")  # Cytoscape edge name: "source (interaction) target"


def edge_pairs():
    """Return (source, target) node names for every edge of the current network."""
    # 1. Parse edge names. Try "name" first, then "shared name"; either can be empty
    #    depending on how the network was imported.
    cols = p4c.get_table_columns("edge", ["name", "shared name"])
    for col in ("name", "shared name"):
        pairs = []
        for n in cols[col].dropna():
            m = PATTERN.match(str(n))
            if m:
                pairs.append(m.groups())
        if pairs:
            return pairs
    # 2. Fallback: build the edge list from the network structure itself.
    g = p4c.create_networkx_from_network()
    label = {n: str(d.get("name", n)) for n, d in g.nodes(data=True)}
    return [(label[u], label[v]) for u, v in g.edges()]


def suid_pairs(preds):
    """Map predicted (source, target) names to Cytoscape node SUIDs.

    py4cytoscape's own name lookup mishandles node names that look like integers
    (yeast: "470"), and can even mistake them for SUIDs, so we resolve SUIDs here.
    """
    df = p4c.get_table_columns("node", ["name"])  # indexed by SUID
    by_name = {}
    for suid, name in zip(df.index, df["name"]):
        by_name.setdefault(str(name), []).append(int(suid))
    pairs, skipped = [], []
    for p in preds:
        s, t = by_name.get(str(p["source"])), by_name.get(str(p["target"]))
        if s and t and len(s) == 1 and len(t) == 1:
            pairs.append([s[0], t[0]])
        else:
            skipped.append((p["source"], p["target"]))
    return pairs, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--method", default="graphlet_l3")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()

    p4c.cytoscape_ping()
    pairs = edge_pairs()
    if not pairs:
        raise SystemExit("No edges found in the current Cytoscape network.")
    print(f"Read {len(pairs)} edges from Cytoscape.")

    r = requests.post(f"{a.api}/api/predict", timeout=300, json={
        "edgelist": "\n".join(f"{s} {t}" for s, t in pairs),
        "method": a.method, "top": a.top})
    r.raise_for_status()
    preds = r.json()["predictions"]
    for p in preds:
        print(f'{p["source"]}\t{p["target"]}\t{p["score"]}')

    to_add, skipped = suid_pairs(preds)
    if skipped:
        print(f"Skipped {len(skipped)} pairs whose nodes were not found uniquely: {skipped}")
    if to_add:
        p4c.add_cy_edges(to_add, edge_type="predicted", directed=False)
    print(f"Added {len(to_add)} predicted edges.")


if __name__ == "__main__":
    main()