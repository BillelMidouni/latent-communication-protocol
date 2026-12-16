import math

import numpy as np
import torch

from lcp.genesis009 import METHODS, choose, exact, world
from lcp.genesis009_network import handshake, links, paths
from lcp.genesis009_quant import KINDS, calibrate, packet
from lcp.genesis009_tasks import cases


def test_bases():
    g = exact()
    assert all(n == math.factorial(6 - len(k)) for k, n in g["S6"].items())
    assert (g["cycle"][""], g["cycle"]["03"], g["cycle"]["01"]) == (12, 2, 1)


def test_disjoint():
    parts = world(0)
    assert len(np.unique(np.vstack(parts), axis=0)) == 1024
    rng = np.random.default_rng(42)
    for method in METHODS:
        ids = []
        for _ in range(16):
            i = choose(method, parts[1], parts[1][ids], ids, rng)
            assert i not in ids
            ids.append(i)


def test_failure_and_validation():
    a = (world(1),)
    assert handshake(a, a, 0, False) == (
        None,
        {"bytes": 7, "ok": False, "history": [], "packets": 3, "anchors": []},
    )
    assert handshake(a, a, 0, True, True)[0] is None
    m, log = handshake(a, a, 0)
    assert m is not None and log["ok"]
    assert len(log["anchors"]) <= 64


def test_routes():
    for kind in ("pair", "reference", "distributed", "transitive"):
        edges = links(6, kind)
        routes = paths(edges | {(j, i) for i, j in edges}, 5, 0)
        assert len(routes) == (1 if kind == "reference" else 5)


def test_matched_wire():
    x = torch.linspace(-1, 1, 256).reshape(2, 128)
    for b in (4, 8, 16, 32):
        for kind in KINDS:
            setup = calibrate(x[None], kind, b)
            v, size = packet(x, kind, b, setup)
            assert size == 2 + 32 * b and torch.isfinite(v).all()
            if kind in ("tensor", "vector", "dynamic"):
                assert (x - v).abs().max() <= 0.08
            if kind == "channel" and b < 16:
                assert len(setup) == 512


def test_queries_balanced():
    for test in (False, True):
        rows = cases(111, test)
        for q in {e[2] for e in rows}:
            assert np.mean([e[3] for e in rows if e[2] == q]) == 0.5


def test_coherent_inversion_breaks_entities_but_preserves_composition():
    from lcp.genesis009 import evaluate

    x = world(0)[-1]
    assert evaluate(-x, (None, np.sign, x)) == [0.0, 1.0]


def test_recorded_controls():
    import json

    from lcp.genesis009 import OUT

    for controls, _ in json.loads((OUT / "network.json").read_text()):
        assert [r["ok"] for r in controls] == [True, False, False, True]
        assert controls[0]["bytes"] == 7 + 4 + (16 + 32) * (2 + 4 * 32)
        assert all(r[1] == [0, 1] for r in controls[3]["operational"])


def test_counterfactuals_and_matched_packets():
    import json

    from lcp.genesis009 import OUT

    for name in ("tasks", "pythia"):
        runs = json.loads((OUT / (name + ".json")).read_text())
        assert len(runs) == 5
        for run in runs:
            cases_ = run["test"]
            for e, j in zip(cases_, run["swap"], strict=True):
                assert cases_[j][2] == e[2] and cases_[j][3] != e[3]
            assert all(len(p) == 80 for p in run["predictions"].values())
    rows = json.loads((OUT / "quant.json").read_text())
    assert len(rows) == 140
    for seed in range(901, 906):
        for b in (4, 8, 16, 32):
            r = {x["kind"]: x for x in rows if x["seed"] == seed and x["bits"] == b}
            assert {x["bytes"] for x in r.values()} == {2 + 32 * b}
            assert r["vector"]["prediction"] == r["tensor"]["prediction"]
