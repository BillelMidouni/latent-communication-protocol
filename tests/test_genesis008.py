import numpy as np
import torch

from lcp.genesis008 import finite, score, split, stats, wire


def test_bounds():
    data = finite()
    masks = np.array(data.pop("fingerprint"))
    np.testing.assert_allclose(masks.mean(0), 0.25 + 0.75 * np.eye(8))
    assert [r["bits"] for r in data.values()] == [1, 3, 3, 2, 3]
    assert all(r["accuracy"] == 1 for r in data.values())


def test_identifiability():
    _, x, c, t = split(1)

    def entities(a):
        return set(map(tuple, a.reshape(-1, 6)))

    assert not entities(x) & (entities(c) | entities(t))
    assert not entities(c) & entities(t)
    p = t.reshape(16, 16, 12)[::-1].reshape(-1, 12)
    assert score(p, t) == 0
    for a, b in zip(stats(t), stats(p), strict=True):
        np.testing.assert_allclose(a["s"], b["s"], atol=1e-10)


def test_codec():
    z = torch.linspace(-1, 1, 16)
    for b in (4, 8, 16, 32):
        y, p, f = wire(z, "vector", b)
        assert f > p == 16 * b
        torch.testing.assert_close(y, wire(z, "tensor", b)[0])
        assert (y - z).abs().max() < 0.08
        a, q, _ = wire(z, "factor", b)
        assert p == q and torch.linalg.matrix_rank(a.view(4, 4)) <= 2
