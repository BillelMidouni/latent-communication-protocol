"""Generate seed summaries and calibration plot."""

import json

import numpy as np

from lcp.genesis008 import OUT


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


def main():
    rows = load("study")
    geo = load("geometry")
    llm = load("llm")
    metrics = {}

    def add(key, values):
        a = np.array(values) * 100
        metrics[key] = [round(float(a.mean()), 3), round(float(a.std(ddof=1)), 3)]

    for k in geo[0]:
        add("A/" + k, [r[k]["accuracy"] for r in geo])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="740" height="375" style="background:white;font:14px sans-serif"><text x="50" y="24">Exact relation accuracy (%) by paired examples · five-seed mean</text>'
    ]
    for i in range(5):
        y = 320 - i * 68
        svg.append(
            f'<path d="M50 {y}h460" stroke="#ddd"/><text x="12" y="{y + 4}">{i * 25}</text>'
        )
    for i, k in enumerate(rows[0][0]["0"]):
        color = [
            "#164a82",
            "#de6020",
            "#12997e",
            "#8050bf",
            "#bb1852",
            "#997309",
            "#444",
        ][i]
        points = []
        for j, n in enumerate(rows[0][0]):
            key = f"B/{k}/{n}"
            add(key, [r[0][n][k] for r in rows])
            x = 52 + 75 * j
            points.append(f"{x},{320 - 2.72 * metrics[key][0]}")
            if not i:
                svg.append(f'<text x="{x}" y="346" text-anchor="middle">{n}</text>')
        svg.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/><text x="540" y="{70 + 32 * i}" fill="{color}">{k}</text>'
        )
    (OUT / "alignment.svg").write_text("".join(svg) + "</svg>")
    for k in rows[0][1]:
        for i in range(3):
            add(f"D/{k}/{i}", [r[1][k][0][i] for r in rows])
    for k in sorted({r["kind"] + str(r["bits"]) for r in llm}):
        for i in range(3):
            add(
                f"LM/{k}/{i}",
                [
                    np.mean(np.array(r["predictions"][i]) == r["labels"])
                    for r in llm
                    if r["kind"] + str(r["bits"]) == k
                ],
            )
    (OUT / "summary.json").write_text(json.dumps(metrics, indent=2))
    for k, v in metrics.items():
        if k.endswith(("/128", "/0")) or k.startswith("A"):
            print(k, v)


if __name__ == "__main__":
    main()
