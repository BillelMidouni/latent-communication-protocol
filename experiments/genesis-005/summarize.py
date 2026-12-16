"""Summarize Genesis-005 group records and plot the float32 calibration curves."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from lcp.repro import write_json

METRICS = ("exact_scene_accuracy", "attribute_accuracy")
METHODS = {"procrustes": "#147d73", "linear": "#325fb3", "nonlinear": "#aa4b22"}


def average(rows):
    return {metric: mean(row[metric] for row in rows) for metric in METRICS}


def summarize(records):
    compatibility, calibration = defaultdict(list), defaultdict(list)
    for record in records:
        width = record["width"]
        for condition, data in record["conditions"].items():
            for precision, matrix in data["matrix"].items():
                cells = defaultdict(list)
                for labels, row in zip(data["pairing_matrix"], matrix):
                    for label, scores in zip(labels, row):
                        cells[label].append(scores)
                for label, rows in cells.items():
                    compatibility[width, precision, condition, label].append(
                        average(rows)
                    )
                if "new_receiver" in data:
                    newcomer = data["new_receiver"]["matrix"][precision]
                    compatibility[
                        width, precision, condition, "onboarding_partner"
                    ].append(newcomer[0][0])
                    compatibility[
                        width, precision, condition, "newcomer_held_out"
                    ].append(average([row[0] for row in newcomer[1:]]))
            if "calibration" in data:
                curve = data["calibration"]
                fits = defaultdict(list)
                for row in curve["fits"]:
                    fits[row["method"], row["examples"]].append(row)
                for method in METHODS:
                    calibration[width, condition, method, 0].append(
                        curve["zero_examples"]
                    )
                for (method, count), rows in fits.items():
                    calibration[width, condition, method, count].append(average(rows))
        baselines = record["baselines"]
        for precision, matrix in baselines["untrained"].items():
            compatibility[width, precision, "untrained", "matched"].append(
                average([row[i] for i, row in enumerate(matrix)])
            )
        for precision, row in baselines["random_projection"].items():
            compatibility[width, precision, "random_projection", "test"].append(row)
        for baseline in ("no_message", "symbolic", "uniform_chance_expected"):
            compatibility[width, "fixed", baseline, "test"].append(baselines[baseline])

    def aggregate(buckets, fields):
        return [
            {
                **dict(zip(fields, key)),
                "groups": len(rows),
                "mean": average(rows),
                "group_sd": {
                    metric: pstdev(row[metric] for row in rows) for metric in METRICS
                },
            }
            for key, rows in sorted(buckets.items())
        ]

    return {
        "compatibility": aggregate(
            compatibility, ("width", "precision", "condition", "pairing")
        ),
        "calibration": aggregate(
            calibration, ("width", "condition", "method", "paired_examples")
        ),
    }


def plot_calibration(path, rows):
    """Use one panel per width and transfer regime, with a shared accuracy scale."""
    widths = sorted({row["width"] for row in rows})
    canvas_width = 110 + 270 * len(widths)
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width}" height="540" '
            f'viewBox="0 0 {canvas_width} 540" role="img" aria-labelledby="title">'
        ),
        '<title id="title">Genesis-005 calibration accuracy by transfer condition</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#222">',
        '<text x="16" y="24" font-size="16">Exact scene accuracy on held-out scenes</text>',
    ]
    for row_index, (condition, label) in enumerate(
        (("fixed", "Independent swaps"), ("randomized", "Population held-out pairs"))
    ):
        top = 72 + 220 * row_index
        svg.append(f'<text x="16" y="{top - 21}" font-weight="bold">{label}</text>')
        for column, width in enumerate(widths):
            left = 66 + 270 * column
            svg.append(f'<text x="{left + 75}" y="{top - 5}">Width {width}</text>')
            for percent in (0, 25, 50, 75, 100):
                y = top + 150 - 1.5 * percent
                svg.append(f'<path d="M {left} {y} h 204" stroke="#ddd"/>')
                if column == 0:
                    svg.append(
                        f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{percent}%</text>'
                    )
            panel = [
                r for r in rows if r["condition"] == condition and r["width"] == width
            ]
            counts = sorted({r["paired_examples"] for r in panel})
            x_coordinates = dict(zip(counts, range(left, left + 205, 34)))
            for count, x in x_coordinates.items():
                svg.append(
                    f'<text x="{x}" y="{top + 167}" text-anchor="middle">{count}</text>'
                )
            for method, color in METHODS.items():
                points = [
                    (
                        x_coordinates[r["paired_examples"]],
                        top + 150 - 150 * r["mean"][METRICS[0]],
                    )
                    for r in panel
                    if r["method"] == method
                ]
                svg.append(
                    '<polyline points="'
                    + " ".join(f"{x},{y:.2f}" for x, y in points)
                    + f'" fill="none" stroke="{color}" stroke-width="2"/>'
                )
    svg.append(
        '<text x="66" y="482">Paired calibration examples · FP32 messages</text>'
    )
    for i, (method, color) in enumerate(METHODS.items()):
        x = 66 + 134 * i
        svg.append(f'<path d="M {x} 506 h 20" stroke="{color}" stroke-width="2"/>')
        svg.append(f'<text x="{x + 25}" y="510">{method.capitalize()}</text>')
    path.write_text("\n".join([*svg, "</g></svg>"]) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.input.glob("width_*_split_*_model_*/metrics.json"))
    if not paths:
        parser.error("no Genesis-005 group records found")
    summary = summarize(
        [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    )
    write_json(args.output / "summary.json", summary)
    plot_calibration(args.output / "calibration.svg", summary["calibration"])


if __name__ == "__main__":
    main()
