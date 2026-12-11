"""Audit the fixed Genesis-002 grid and summarize final-epoch counts."""

import json
from pathlib import Path
from statistics import mean, stdev

DIMENSIONS = (1, 2, 4, 8, 16, 32)
SEEDS = range(42, 47)
METRICS = ("attribute_accuracy", "exact_scene_accuracy")


def read_run(path, dimension, seed):
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index("{")
    epochs = [json.loads(line) for line in lines[:start]]
    summary = json.loads("\n".join(lines[start:]))
    expected = {
        "seed": seed,
        "message_dim": dimension,
        "epochs": 100,
        "train_scenes": 48,
        "test_scenes": 16,
    }
    if any(summary[key] != value for key, value in expected.items()):
        raise ValueError(f"{path}: unexpected run metadata")
    last = epochs[-1]
    if last["epoch"] != 100 or any(
        last[key] != summary["trained"][key] for key in METRICS
    ):
        raise ValueError(f"{path}: final epoch disagrees with summary")
    return summary


def summarize(directory):
    expected = {f"dim_{dim}_seed_{seed}.log" for dim in DIMENSIONS for seed in SEEDS}
    if {path.name for path in directory.glob("*.log")} != expected:
        raise ValueError("Unexpected Genesis-002 log inventory")
    for dim in DIMENSIONS:
        runs = [
            read_run(directory / f"dim_{dim}_seed_{seed}.log", dim, seed)
            for seed in SEEDS
        ]
        print(f"Dimension {dim}")
        for stage in ("trained", "untrained", "no_message_baseline"):
            cells = []
            for metric, denominator in zip(METRICS, (48, 16)):
                raw = [run[stage][metric] * denominator for run in runs]
                counts = [round(value) for value in raw]
                if any(abs(a - b) > 1e-5 for a, b in zip(raw, counts)):
                    raise ValueError("Accuracy disagrees with integer counts")
                rates = [100 * value / denominator for value in counts]
                cells.append(
                    f"{sum(counts)}/{denominator * len(runs)} "
                    f"({mean(rates):.2f}% ± {stdev(rates):.2f} pp)"
                )
            print(f"  {stage}: {' | '.join(cells)}")


if __name__ == "__main__":
    summarize(Path(__file__).parent)
