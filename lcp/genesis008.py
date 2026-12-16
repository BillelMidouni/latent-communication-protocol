"""Finite relational communication experiments."""

import itertools
import json
import math
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lcp.protocol.serialization import decode, encode, from_tensor, to_tensor

OUT = Path("experiments/genesis-008")


def scenes(ids):
    a, b = np.meshgrid(ids, ids, indexing="ij")
    return ((np.stack([a, b], -1).reshape(-1, 2, 1) >> np.arange(6)) & 1).reshape(
        -1, 12
    ) * 2.0 - 1


def agent(seed, width, train, deep=False, fit=True):
    torch.manual_seed(seed)
    net = nn.Sequential(
        *([nn.Linear(12, 32), nn.Tanh()] if deep else []),
        nn.Linear(32 if deep else 12, width),
        nn.Tanh(),
    ).double()
    head = nn.Linear(width, 12).double()
    x = torch.tensor(train)
    opt = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=0.02)
    if fit:
        for _ in range(120):
            loss = (head(net(x)) - x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return (
        lambda t: net(torch.tensor(t)).detach().numpy(),
        lambda t: head(torch.tensor(t)).detach().numpy(),
    )


def score(pred, x):
    def relation(t):
        return t[:, :6] * t[:, 6:] > 0

    return float((relation(pred) == relation(x)).all(1).mean())


def stats(x):
    t = x.reshape(16, 16, -1)
    out = []
    for i in range(3):
        m = np.moveaxis(t, i, 0).reshape(t.shape[i], -1)
        s = np.linalg.svd(m, compute_uv=False)
        p = s**2 / (s @ s)
        out.append(
            {
                "rank": int(np.linalg.matrix_rank(m)),
                "effective": int(sum(s > s[0] * 0.01)),
                "entropy": float(-p @ np.log2(p + 1e-30)),
                "s": s.tolist(),
            }
        )
    return out


def split(seed):
    rng = np.random.default_rng(seed)
    a, b, c = np.split(rng.permutation(64), [32, 48])
    return rng, scenes(a), rng.permutation(scenes(b))[:128], scenes(c)


def experiment(seed):
    rng, x, _c, t = split(seed)
    f, h = agent(seed * 100, 16, x)
    g, _ = agent(seed * 100 + 1, 24, x, True)
    u, _ = agent(seed * 100 + 2, 16, x, fit=False)
    z = f(t)
    q = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    base = stats(z)
    rows = {}
    for name, v in {
        "reference": z,
        "orthogonal": z @ q,
        "invertible": z @ q @ np.diag(np.geomspace(0.1, 10, 16)),
        "semantic": z.reshape(16, 16, -1)[::-1].reshape(z.shape),
        "deep": g(t),
        "untrained": u(t),
        "projection": t @ rng.normal(size=(12, 16)),
        "symbolic": t,
    }.items():
        st = stats(v)

        def profile(s):
            return np.concatenate(
                [
                    np.pad(a["s"], (0, 24 - len(a["s"]))) / np.linalg.norm(a["s"])
                    for a in s
                ]
            )

        rows[name] = {
            "modes": st,
            "distance": float(np.linalg.norm(profile(st) - profile(base))),
            "accuracy": score(
                h(np.pad(v[:, :16], ((0, 0), (0, max(0, 16 - v.shape[1]))))), t
            ),
        }
    return rows


def wire(x, kind, bits):
    blocks = x.float().reshape(-1, 4, 4)
    if kind == "factor":
        u, s, v = torch.linalg.svd(blocks)
        a = s[:, :2, None].sqrt()
        blocks = torch.cat((u.transpose(1, 2)[:, :2] * a, v[:, :2] * a), 1)
    if kind in ("vector", "wide"):
        blocks = blocks.flatten()
    if bits >= 16:
        packed = blocks.to(torch.float16 if bits == 16 else torch.float32)
    else:
        limit = (1 << (bits - 1)) - 1
        scale = 16 if kind == "wide" else 1
        packed = ((blocks / scale).clamp(-1, 1) * limit).round().to(torch.int8)
        if bits == 4:
            n = packed.flatten() + 7
            packed = n[::2] * 16 + n[1::2]
    frame = encode(
        from_tensor(packed, space="lcp008", encoder=kind, adapter=f"b{bits}")
    )
    msg = decode(frame)
    y = to_tensor(msg)
    if bits == 4:
        y = torch.stack(((y >> 4) & 15, y & 15), 1).flatten() - 7
    y = y.float().reshape(-1, 4, 4)
    if bits < 16:
        y *= scale / limit
    if kind == "factor":
        y = y[:, :2].transpose(1, 2) @ y[:, 2:]
    return y.reshape(x.shape), len(msg.payload) * 8, len(frame) * 8


def ridge(x, y):
    return np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[1]), x.T @ y)


def polar(a):
    u, _, v = np.linalg.svd(a, full_matrices=False)
    return u @ v


def root(a):
    d, u = np.linalg.eigh(a.T @ a + 0.01 * np.eye(a.shape[1]))
    return (u * d**0.5) @ u.T


def align(a, b, t):
    x, y = a - a.mean(0), b - b.mean(0)
    q = t - a.mean(0)

    def kernel(v):
        return np.exp(-((v[:, None] - x) ** 2).mean(2))

    rx, ry = root(x), root(y)
    wx = np.linalg.inv(rx)
    cross = x.T @ y
    # Tucker projection of calibration × row × column.
    cube = y.reshape(-1, 4, 4)
    left, right = [
        np.linalg.svd(np.moveaxis(cube, i, 0).reshape(4, -1))[0][:, :3] for i in (1, 2)
    ]
    basis = np.kron(left, right)
    maps = {
        "linear": q @ ridge(x, y),
        "orthogonal": q @ polar(cross),
        "cca": q @ wx @ polar(wx @ cross @ np.linalg.inv(ry)) @ ry,
        "nonlinear": kernel(q) @ ridge(kernel(x), y),
        "factor": (q @ ridge(x, y @ basis)) @ basis.T,
        "relation": (q @ x.T) @ ridge(x @ x.T, y),
    }
    return {k: z + b.mean(0) for k, z in maps.items()}


def study(seed):
    rng, x, c, t = split(seed)
    f, _ = agent(seed * 100 + 3, 24, x, True)
    g, h = agent(seed * 100 + 4, 16, x)
    a, b = f(c), g(c)
    # Match unordered training clouds by sorted inner products to all other points.
    p, r = f(x), g(rng.permutation(x))

    def signature(v):
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return np.sort(v @ v.T)[:, ::16]

    i = ((signature(p)[:, None] - signature(r)) ** 2).sum(2).argmin(1)
    results = {}
    for n in (0, 4, 8, 16, 32, 64, 128):
        maps = (
            align(a[:n], b[:n], f(t))
            if n
            else dict.fromkeys(
                ("linear", "orthogonal", "cca", "nonlinear", "factor", "relation"),
                f(t)[:, :16],
            )
        )
        maps["invariant"] = f(t) @ ridge(
            np.vstack([p, a[:n] * 8]), np.vstack([r[i], b[:n] * 8])
        )
        results[n] = {k: score(h(v), t) for k, v in maps.items()}
    order = rng.permutation(len(t))

    def measure(y):
        return [
            score(y[ix], t) for ix in (np.arange(len(t)), order, np.arange(len(t)) ^ 1)
        ]

    d = {}
    bridge = ridge(a, b)
    for kind, bits in itertools.product(("tensor", "vector", "factor"), (32, 16, 8, 4)):
        batch = [wire(z, kind, bits) for z in torch.tensor(f(t) @ bridge)]
        d[f"{kind}{bits}"] = [
            measure(h(torch.stack([z for z, _, _ in batch]).double().numpy())),
            *batch[0][1:],
        ]
    for k in ("symbol", "text", "hex", "zlib"):

        def send(z, k=k):
            raw = np.packbits(z > 0).tobytes()
            if k == "hex":
                return raw.hex()[:3].encode()
            if k == "text":
                return " ".join(map(str, (z > 0).astype(int))).encode()
            return zlib.compress(raw) if k == "zlib" else raw

        def read(v, k=k):
            if k == "hex":
                v = bytes.fromhex(v.decode() + "0")
            if k == "text":
                return list(map(int, v.split()))
            return np.unpackbits(
                np.frombuffer(zlib.decompress(v) if k == "zlib" else v, np.uint8)
            )[:12]

        payload = list(map(send, t))
        d[k] = [
            measure(np.array(list(map(read, payload))) * 2.0 - 1),
            len(payload[0]) * 8,
            None,
        ]
    return results, d


def finite():
    perms = list(itertools.permutations(range(3)))
    tasks = {
        "parity": lambda x, y: (x.bit_count() + y.bit_count()) % 2,
        "equality": lambda x, y: int(x == y),
        "index": lambda x, y: x >> y & 1,
        "composition": lambda x, y: y[x[0]],
        "reach": lambda x, y: int(bool(x & y)),
    }
    out = {}
    for name, fn in tasks.items():
        xs = perms if name == "composition" else range(8)
        ys = range(3) if name == "index" else xs
        table = np.array([[fn(x, y) for y in ys] for x in xs])
        code, ids = np.unique(table, axis=0, return_inverse=True)
        bits = (len(code) - 1).bit_length()
        frames = [int(i).to_bytes(math.ceil(bits / 8), "big") for i in ids.flatten()]
        pred = code[[int.from_bytes(v, "big") for v in frames]]
        out[name] = {
            "table": table.tolist(),
            "rank": int(np.linalg.matrix_rank(table)),
            "bits": bits,
            "accuracy": float((pred == table).mean()),
            "routes": {
                k: {
                    "rounds": d,
                    "payload": len(frames[0]) * 8,
                    "link_bits": d * len(frames[0]) * 8,
                }
                for k, d in {"ring": 3, "star": 2, "complete": 1}.items()
            },
        }
    # Exhaust both public masks including the zero mask.
    out["fingerprint"] = []
    for a, b in itertools.product(range(8), repeat=2):

        def digest(x, a=a, b=b):
            return bytes([2 * ((a & x).bit_count() % 2) + (b & x).bit_count() % 2])

        out["fingerprint"].append(
            [[int(digest(x) == digest(y)) for y in range(8)] for x in range(8)]
        )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = [experiment(i) for i in range(1, 6)]
    (OUT / "geometry.json").write_text(json.dumps(data))
    for k in data[0]:
        print(k, np.mean([[r[k]["distance"], r[k]["accuracy"]] for r in data], 0))

    rows = [study(i) for i in range(1, 6)]
    (OUT / "study.json").write_text(json.dumps(rows))
    (OUT / "finite.json").write_text(json.dumps(finite()))
