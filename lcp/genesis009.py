"""Controlled grounded negotiation."""

import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

OUT = Path("experiments/genesis-009")
BUDGET = (0, 1, 2, 4, 8, 16, 32, 64, 128)
METHODS = ("random", "diversity", "volume", "D", "uncertainty", "gain", "relation")


def exact():
    p = list(itertools.permutations(range(6)))
    cycle = [a for a in p if all((a[i] - a[i - 1]) % 6 in (1, 5) for i in range(6))]
    return {
        name: {
            "".join(map(str, b)): sum(all(a[i] == i for i in b) for a in group)
            for k in range(7)
            for b in itertools.combinations(range(6), k)
        }
        for name, group in [("S6", p), ("cycle", cycle)]
    }


def world(seed):
    ids = np.random.default_rng(1000 + seed).permutation(1024)
    return np.split(((ids[:, None] >> np.arange(10)) & 1) * 2.0 - 1, [512, 768, 832])


def agent(seed, i, parts, new=False):
    key = 100 * seed + i
    rng = np.random.default_rng(2000 + key)
    perm = rng.permutation(10)
    torch.manual_seed(4000 + key)
    w = 14 + i % 3 * 4
    layers = (
        [nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, w)]
        if new
        else [nn.Linear(10, 28), nn.Tanh(), nn.Linear(28, w)]
        if i % 2
        else [nn.Linear(10, w)]
    )
    enc = nn.Sequential(*layers, nn.Tanh())
    head = nn.Linear(w, 10)
    opt = torch.optim.Adam([*enc.parameters(), *head.parameters()], lr=0.025)
    x = torch.tensor(np.vstack(parts)[:, perm], dtype=torch.float32)
    for _ in range(100):
        z = x[:512]
        loss = (head(enc(z)) - z).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        values = np.split(enc(x).numpy(), [512, 768, 832])
    return (
        values,
        lambda a: np.sign(
            a @ head.weight.detach().numpy().T + head.bias.detach().numpy()
        ),
        x[832:].numpy(),
    )


def fit(x, y):
    return np.linalg.solve(x.T @ x + 0.02 * np.eye(x.shape[1]), x.T @ y)


def choose(method, x, y, idx, rng):
    if method == "random" or not idx:
        return int(rng.choice(np.setdiff1d(np.arange(len(x)), idx)))
    a = x[idx]
    if method == "diversity":
        s = ((x[:, None] - a) ** 2).sum(2).min(1)
    elif method == "volume":
        _, _, v = np.linalg.svd(a, full_matrices=False)
        s = (
            ((x - x @ v.T @ v) ** 2).sum(1)
            if len(a) < x.shape[1]
            else abs(x @ np.linalg.pinv(a)).max(1)
        )
    elif method == "relation":
        # Cover signed pair products in the requester's feature space.
        u, v = np.triu_indices(x.shape[1], 1)
        r = x[:, u] * x[:, v]
        s = ((r[:, None] - r[idx]) ** 2).sum(2).min(1)
    else:
        if method == "uncertainty":
            # Bootstrap disagreement using only received responses.
            predictions = []
            for _ in range(5):
                j = rng.integers(len(idx), size=len(idx))
                predictions.append(x @ fit(a[j], y[j]))
            s = np.var(predictions, axis=0).sum(1)
        else:
            prior = 0.02 if method == "D" else 1.0
            s = np.log1p(
                (x @ np.linalg.inv(a.T @ a + prior * np.eye(x.shape[1])) * x).sum(1)
                / prior
            )
    s[idx] = -np.inf
    return int(s.argmax())


def evaluate(z, b):
    pred = b[1](z)
    truth = b[2]

    def chain(v):
        a, c, d = np.split(v, 3)
        return (a * c) * (np.roll(c, 1, axis=1) * d)

    return [
        float((v == w).all(1).mean())
        for v, w in [(pred, truth), (chain(pred), chain(truth))]
    ]


def active(seed, a, b, method):
    x, y = a[0][1], b[0][1]
    rng = np.random.default_rng(6000 + seed)
    ids = []
    replies = []
    cost = 0
    # Public event handles are independent of storage order at the responder.
    table = {
        int(i): y[i] for i in np.random.default_rng(seed + 5000).permutation(len(y))
    }
    rows = {}
    for n in BUDGET:
        while len(ids) < n:
            i = choose(method, x, np.array(replies), ids, rng)
            ids.append(i)
            request = i.to_bytes(2, "little")
            response = table[int.from_bytes(request, "little")].astype("<f4").tobytes()
            cost += len(request) + len(response)
            replies.append(np.frombuffer(response, "<f4"))
        z = (
            a[0][3] @ fit(x[ids], np.array(replies))
            if n
            else np.pad(a[0][3], ((0, 0), (0, 4)))
        )
        raw = z.astype("<f4").tobytes()
        received = np.frombuffer(raw, "<f4").reshape(z.shape)
        rows[n] = [evaluate(received, b), cost, len(raw) // len(z)]
    return rows, ids


if __name__ == "__main__":
    torch.set_num_threads(1)
    (OUT / "exact.json").write_text(json.dumps(exact()))
    rows = []
    for seed in range(5):
        parts = world(seed)
        a, b = [agent(seed, i, parts) for i in range(2)]
        rows.append({m: active(seed, a, b, m) for m in METHODS})
    (OUT / "active.json").write_text(json.dumps(rows))
    for m in METHODS:
        print(m, np.mean([[r[m][0][n][0][0] for n in BUDGET] for r in rows], 0))
