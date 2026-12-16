"""Cross-family grounded tasks, one query per receiver call."""

import argparse
import itertools
import json
import random
import zlib
from unittest.mock import patch

import torch
from torch import nn

from lcp.genesis007 import ANSWERS, MODELS, Compressor, FrozenLM
from lcp.genesis009 import OUT

TASKS = ("attributes", "binding", "relation", "math", "hops")


def cases(seed, test):
    rng = random.Random(seed)
    rows = []
    for task in TASKS:
        for _ in range(2 if test else 3):
            name = ("T" if test else "R") + str(rng.getrandbits(30))
            for a, b, q in itertools.product(range(2), repeat=3):
                if task == "attributes":
                    fact = f"red={a}, tall={b}"
                    question = "Give " + ("tall" if q else "red")
                elif task == "binding":
                    fact = f"{name}A holds {a}. {name}B holds {b}."
                    question = f"Value of {name}" + ("B" if q else "A")
                elif task == "relation":
                    fact = f"f(0)={a}, f(1)={b}"
                    question = f"g(0)={q}. Give f(g(0))"
                elif task == "math":
                    fact = f"x={a}, y={b}"
                    question = f"Give (x+y+{q}) mod 2"
                else:
                    fact = f"0 leads to {a}, 1 leads to {b}"
                    question = (
                        f"Start at {1 - q}, flip once, follow link, then flip. End"
                    )
                y = solve(task, a, b, q)
                context = (
                    f"Entry {name} reads {fact}." if test else f"Record {name}: {fact}."
                )
                rows.append((task, context, question + "? Reply 0 or 1:", y, a, b, q))
    rng.shuffle(rows)
    return rows


def solve(task, a, b, q):
    if task == "math":
        return a ^ b ^ q
    return (a, b)[q] ^ int(task == "hops")


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pythia", action="store_true")
    extra = parser.parse_args().pythia
    model = (
        ("EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c")
        if extra
        else MODELS["qwen"]
    )
    s, r = FrozenLM(*model, "cpu"), FrozenLM(*MODELS["smollm"], "cpu")
    ids = r.answer_ids(ANSWERS)
    records = []
    with patch.object(s.model, "generate", side_effect=AssertionError):
        for seed in range(5):
            train, test = cases(10000 + seed, False), cases(11000 + seed, True)

            def hidden(rows):
                batches = [
                    s.hidden([e[1] for e in rows[j : j + 8]], -1)
                    for j in range(0, len(rows), 8)
                ]
                width = max(x.size(1) for x, _ in batches)
                return torch.cat(
                    [
                        nn.functional.pad(x, (0, 0, 0, width - x.size(1)))
                        for x, _ in batches
                    ]
                ), torch.cat(
                    [nn.functional.pad(m, (0, width - m.size(1))) for _, m in batches]
                )

            x, m = hidden(train)
            u, v = hidden(test)
            labels = torch.tensor([e[3] for e in train])
            queries = [e[2] for e in test]

            def predict(q, prefix=None, r=r, ids=ids):
                return torch.cat(
                    [
                        r.answer_logits(
                            q[i : i + 8],
                            ids,
                            None if prefix is None else prefix[i : i + 8],
                        ).argmax(1)
                        for i in range(0, len(q), 8)
                    ]
                ).tolist()

            with torch.no_grad():
                result = {
                    "text": predict([e[1] + " " + e[2] for e in test]),
                    "none": predict(queries),
                }
            result["symbol"] = []
            result["compressed"] = []
            sizes = []
            for task, ctx, _, _, a, b, q in test:
                raw = bytes([2 * a + b])
                packed = zlib.compress(raw)
                sizes.append([len(ctx.encode()), len(raw), len(packed)])
                for k, data in (
                    ("symbol", raw),
                    ("compressed", zlib.decompress(packed)),
                ):
                    result[k].append(solve(task, data[0] >> 1, data[0] & 1, q))
            order = torch.randperm(
                len(test), generator=torch.Generator().manual_seed(12000 + seed)
            )
            swap = [
                next(
                    j
                    for j, t in enumerate(test)
                    if t[:1] == e[:1]
                    and t[2] == e[2]
                    and t[4:6]
                    == ((1 - e[4], e[5]) if e[0] == "math" else (1 - e[4], 1 - e[5]))
                    and t[1].split()[1] == e[1].split()[1]
                )
                for e in test
            ]
            losses = {}
            for kind in ("attention", "random"):
                torch.manual_seed(
                    13000 + 1000 * extra + seed + 100 * (kind == "random")
                )
                comp = Compressor(s.hidden_size, 2, 128, kind)
                dec = nn.Linear(128, r.hidden_size)
                with torch.no_grad():
                    dec.weight.mul_(0.02)
                    dec.bias.zero_()
                opt = torch.optim.AdamW(
                    [*comp.parameters(), *dec.parameters()], lr=0.003
                )
                gen = torch.Generator().manual_seed(14000 + seed)
                losses[kind] = []
                for _ in range(3):
                    for i in torch.randperm(len(train), generator=gen).split(10):
                        logits = r.answer_logits(
                            [train[j][2] for j in i], ids, dec(comp(x[i], m[i]))
                        )
                        loss = nn.functional.cross_entropy(logits, labels[i])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        losses[kind].append(loss.item())
                with torch.no_grad():
                    p = dec(comp(u, v).half().float())
                    result[kind] = predict(queries, p)
                    result[kind + "_shuffle"] = predict(queries, p[order])
                    result[kind + "_swap"] = predict(queries, p[swap])
            records.append(
                {
                    "seed": seed,
                    "test": test,
                    "predictions": result,
                    "sizes": sizes,
                    "losses": losses,
                    "shuffle": order.tolist(),
                    "swap": swap,
                }
            )
            (OUT / ("pythia.json" if extra else "tasks.json")).write_text(
                json.dumps(records)
            )
            print(seed, flush=True)


if __name__ == "__main__":
    main()
