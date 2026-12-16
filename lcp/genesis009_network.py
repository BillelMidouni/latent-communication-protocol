"""Simulated reliable ordered binary links with an external stimulus catalogue."""

import json
from collections import deque

import numpy as np
import torch

from lcp.genesis009 import OUT, agent, choose, evaluate, fit, world


def handshake(a, b, seed, grounded=True, scramble=False):
    x, y = a[0][1], b[0][1]
    rng = np.random.default_rng(seed)
    trace = []

    def send(raw):
        trace.append(len(raw))
        return raw

    caps = [send(bytes([1, z.shape[1], int(grounded)])) for z in (x, y)]
    ids = []
    history = []

    def finish(ok, weights=None):
        send(bytes([int(ok)]))
        return weights, {
            "ok": ok,
            "history": history,
            "bytes": sum(trace),
            "packets": len(trace),
            "anchors": ids.copy(),
        }

    if not all(c[2] for c in caps):
        return finish(False)
    order = rng.permutation(256) if scramble else np.arange(256)
    replies = []

    def exchange(i, valid=False):
        # Two bytes select an environment event. The requester presents its own latent too.
        code = int.from_bytes(send((i + 256 * valid).to_bytes(2, "little")), "little")
        left, right = (a[0][2], b[0][2]) if code >= 256 else (x, y[order])
        j = code % 256
        if valid and scramble:
            j = (j + 1) % 64
        source = np.frombuffer(send(left[code % 256].astype("<f4").tobytes()), "<f4")
        dest = np.frombuffer(send(right[j].astype("<f4").tobytes()), "<f4")
        return source, dest

    for step, n in enumerate((8, 16, 32, 64)):
        while len(ids) < n:
            i = choose("D", x, None, ids, rng)
            ids.append(i)
            replies.append(exchange(i))
        p, q = map(np.array, zip(*replies, strict=True))
        f, g = fit(p, q), fit(q, p)
        u, v = map(
            np.array,
            zip(
                *(exchange(i, True) for i in range(step * 16, step * 16 + 16)),
                strict=True,
            ),
        )
        errors = [
            float(np.linalg.norm(t - w @ m) / np.linalg.norm(t))
            for w, t, m in ((u, v, f), (v, u, g))
        ]
        history.append([n, errors])
        votes = [send(bytes([int(e <= 0.35)])) for e in errors]
        if all(v[0] for v in votes):
            return finish(True, (f, g))
    return finish(False)


def deployment(seed, a, b, flags):
    maps, log = handshake(a, b, 90000 + seed * 1000 + 1, *flags)
    if maps is not None:
        log["operational"] = []
        for start, end, m in ((a, b, maps[0]), (b, a, maps[1])):
            raw = (start[0][3] @ m).astype("<f4").tobytes()
            received = np.frombuffer(raw, "<f4").reshape(192, -1)
            log["operational"].append(
                [
                    len(raw) // 192,
                    evaluate(received, end),
                    evaluate(received[::-1], end),
                ]
            )
    return log


def paths(edges, start, removed=None):
    routes = {start: []}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for i, j in sorted(edges):
            if i == u and j != removed and j not in routes:
                routes[j] = [*routes[i], (i, j)]
                queue.append(j)
    return routes


def links(n, mode):
    if mode == "pair":
        return {(i, j) for j in range(n) for i in range(j)}
    if mode == "reference":
        return {(0, j) for j in range(1, n)}
    chain = {(j - 1, j) for j in range(1, n)}
    return chain | {(0, n - 1)} if mode == "distributed" and n > 2 else chain


def population(seed, n):
    parts = world(seed)
    agents = [agent(seed, i, parts) for i in range(n)] + [
        agent(seed, 20 + n, parts, True)
    ]
    cache = {}
    results = {}
    for mode in ("pair", "reference", "distributed", "transitive"):
        initial = links(n, mode)
        extra = links(n + 1, mode) - initial
        edges = {}
        costs = []
        for group in (initial, extra):
            total = 0
            for i, j in sorted(group):
                if (i, j) not in cache:
                    cache[i, j] = handshake(
                        agents[i], agents[j], 90000 + seed * 1000 + i * 20 + j
                    )
                weights, log = cache[i, j]
                total += log["bytes"]
                if weights:
                    edges[i, j], edges[j, i] = weights
            costs.append(total)
        records = []
        for remove in (None, 0):
            routes = paths(edges, n, remove)
            for i in range(n):
                if i == remove:
                    continue
                for start, end in ((n, i), (i, n)):
                    path = (
                        routes.get(i) if start == n else paths(edges, i, remove).get(n)
                    )
                    if path is None:
                        records.append([remove, start, end, None, 0, 0, None])
                        continue
                    z = agents[start][0][3]
                    original = z
                    bits = 0
                    for e in path:
                        raw = (z @ edges[e]).astype("<f4").tobytes()
                        bits += 8 * len(raw) // len(z)
                        z = np.frombuffer(raw, "<f4").reshape(len(z), -1)
                    score = evaluate(z, agents[end])[0]
                    for u, v in reversed(path):
                        z = z @ edges[v, u]
                    records.append(
                        [
                            remove,
                            start,
                            end,
                            len(path),
                            score,
                            bits,
                            float(
                                np.linalg.norm(z - original) / np.linalg.norm(original)
                            ),
                        ]
                    )
        results[mode] = [costs, records]
    return results, {f"{i}-{j}": v[1] for (i, j), v in cache.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in range(5):
        a, b = [agent(seed, i, world(seed)) for i in range(2)]
        controls = [
            deployment(seed, a, b, flags)
            for flags in [(True, False), (False, False), (True, True)]
        ]
        # Coherent environment mismatch only during grounding. This intervention
        # is invisible to the protocol, which receives the usual capability bit.
        train, pool, valid, test = world(seed)
        inverted = agent(seed, 1, [train, -pool, -valid, test])
        controls.append(deployment(seed, a, inverted, (True, False)))
        print(seed, [(r["ok"], r["bytes"]) for r in controls], flush=True)
        rows.append([controls, {n: population(seed, n) for n in (2, 3, 5, 10)}])
    (OUT / "network.json").write_text(json.dumps(rows))
