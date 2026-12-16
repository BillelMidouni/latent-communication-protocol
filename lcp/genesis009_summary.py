"""Recompute unweighted fit-level summaries and SVG figures."""

import json

import numpy as np

from lcp.genesis009 import BUDGET, METHODS, OUT


def load(stem):
    return json.loads((OUT / (stem + ".json")).read_text())


def stats(x):
    a = np.array(x)
    if len(a) != 5:
        raise ValueError("Incomplete run")
    return [float(a.mean()), float(a.std(ddof=1))]


def chart(stem, title, data):
    height = 80 + len(data) * 34
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" style="font:14px sans-serif"><rect width="100%" height="100%" fill="white"/><text x="12" y="23" font-weight="bold">{title}</text>'
    ]
    for i, (name, (mean, sd)) in enumerate(data.items()):
        y = 46 + i * 34
        color = "#12746b" if i % 2 else "#285583"
        parts.append(
            f'<text x="12" y="{y + 14}">{name}</text><rect x="174" y="{y}" width="{mean * 410}" height="19" fill="{color}"/><text x="603" y="{y + 14}">{100 * mean:.2f} ± {100 * sd:.2f}</text>'
        )
    parts.append(
        f'<text x="12" y="{height - 10}">Accuracy (%) · mean ± sample SD across five fits</text></svg>'
    )
    (OUT / (stem + ".svg")).write_text("".join(parts))


def task_summary(rows):
    result = {}
    for name in rows[0]["predictions"]:
        result[name] = {}
        for task in ("attributes", "binding", "relation", "math", "hops", "all"):
            single = []
            joint = []
            for r in rows:
                groups = {}
                for e, p in zip(r["test"], r["predictions"][name], strict=True):
                    if task in ("all", e[0]):
                        groups.setdefault((e[0], e[1]), []).append(e[3] == p)
                assert all(len(v) == 2 for v in groups.values())
                single.append(np.mean(list(groups.values())))
                joint.append(np.mean([all(v) for v in groups.values()]))
            result[name][task] = [stats(single), stats(joint)]
    return result


def main():
    active = load("active")
    b = {
        m: {
            str(n): [stats([r[m][0][str(n)][0][i] for r in active]) for i in range(2)]
            for n in BUDGET
        }
        for m in METHODS
    }
    chart(
        "selection",
        "Eight grounded probes · exact recovery",
        {m: b[m]["8"][0] for m in METHODS},
    )
    quant = load("quant")
    f = {}
    for key in sorted({(r["bits"], r["kind"]) for r in quant}):
        group = [r for r in quant if (r["bits"], r["kind"]) == key]
        f[f"{key[0]}/{key[1]}"] = {
            k: stats([v(r) for r in group])
            for k, v in {
                "accuracy": lambda r: r["accuracy"][0],
                "shuffle": lambda r: r["accuracy"][1],
                "swap": lambda r: r["accuracy"][2],
                "mse": lambda r: np.mean(r["mse"]),
                "codec_us": lambda r: r["codec_ns"] / 40000,
                "receiver_us": lambda r: r["receiver_ns"] / 40000,
            }.items()
        }
    chart(
        "replication",
        "Four-bit retrieval · 130 bytes per message",
        {k[2:]: v["accuracy"] for k, v in f.items() if k.startswith("4/")},
    )
    net = load("network")
    d = {}
    for n in ("2", "3", "5", "10"):
        for mode in net[0][1][n][0]:
            values = []
            for r in net:
                cost, data = r[1][n][0][mode]
                before = [a for a in data if a[0] is None]
                after = [a for a in data if a[0] == 0]
                values.append(
                    [
                        *cost,
                        np.mean([a[4] for a in before]),
                        np.mean([a[4] for a in after]),
                        np.mean([a[5] for a in before]),
                        np.mean([a[6] for a in before if a[6] is not None]),
                    ]
                )
            d[n + "/" + mode] = [stats(v) for v in zip(*values, strict=True)]
    c = {
        k: stats([np.mean([a[1][k] for a in r[0][0]["operational"]]) for r in net])
        for k in (0, 1)
    }
    result = {"active": b, "network": d, "handshake": c, "quant": f}
    for stem in ("tasks", "pythia"):
        result[stem] = task_summary(load(stem))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
