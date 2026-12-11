"""Genesis-004: frozen cross-seed transfer and few-shot calibration."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lcp.genesis003 import loss, partitions, predict, scores
from lcp.genesis_pair import MODEL_SEEDS, SPLIT_SEEDS, WIDTHS, train_pair
from lcp.repro import environment, generator, initialize, write_json

BUDGETS = (1, 2, 4, 8, 16, 32)
REPLICATES = (0, 1)


def affine(features, weight, bias):
    return features @ weight + bias


def procrustes(source, target, regularization):
    """Fit a centered orthogonal map with an optional identity prior."""
    source_mean, target_mean = source.mean(0), target.mean(0)
    cross = (source - source_mean).T @ (target - target_mean) / len(source)
    u, _, vh = torch.linalg.svd(cross + regularization * torch.eye(source.shape[-1]))
    rotation = u @ vh
    return rotation, target_mean - source_mean @ rotation


def ridge(source, target, regularization):
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    gram = x @ x.T + len(x) * regularization * torch.eye(len(x))
    weight = torch.eye(x.shape[-1]) + x.T @ torch.linalg.solve(gram, y - x)
    return weight, target_mean - source_mean @ weight


@torch.no_grad()
def select_affine(fit, source, target, validation_source, validation, receiver):
    candidates = []
    penalties = (0.001, 0.1, 1.0, 10.0)
    if fit is procrustes and len(source) > 1:
        penalties = (*penalties, 0.0)
    for penalty in penalties:
        weight, bias = fit(source, target, penalty)
        validation_loss = loss(
            receiver, affine(validation_source, weight, bias), validation
        )
        candidates.append((validation_loss.item(), penalty, weight, bias))
    value, penalty, weight, bias = min(candidates, key=lambda row: row[0])
    return weight, bias, {"regularization": penalty, "validation_loss": value}


class ResidualAdapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, messages):
        return messages + self.delta(messages)


def select_nonlinear(source, target, validation_source, validation, receiver, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = ResidualAdapter(source.shape[-1])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01, weight_decay=0.01)
    best = float("inf")
    for step in range(1, 41):
        optimizer.zero_grad()
        F.mse_loss(adapter(source), target).backward()
        optimizer.step()
        if step in (1, 5, 15, 40):
            with torch.no_grad():
                value = loss(receiver, adapter(validation_source), validation).item()
            if value < best:
                best, selected_step = value, step
                state = {
                    key: value.clone() for key, value in adapter.state_dict().items()
                }
    adapter.load_state_dict(state)
    return adapter.eval(), {"step": selected_step, "validation_loss": best}


def evaluate_calibration(x, y, validation, test, receiver, width, orders):
    train_x, val_x, test_x = x
    train_y = y[0]
    records = []
    for replicate, order in enumerate(orders):
        for count in BUDGETS:
            indices = order[:count]
            source, target = train_x[indices], train_y[indices]
            for name, fit in (("procrustes", procrustes), ("linear", ridge)):
                weight, bias, selection = select_affine(
                    fit, source, target, val_x, validation, receiver
                )
                with torch.no_grad():
                    metrics = scores(
                        predict(receiver, affine(test_x, weight, bias)), test
                    )
                records.append(
                    {
                        "replicate": replicate,
                        "examples": count,
                        "method": name,
                        "parameters_stored": width * (width + 1),
                        "selection": selection,
                        **metrics,
                    }
                )
            adapter, selection = select_nonlinear(
                source, target, val_x, validation, receiver, 30_000 + replicate
            )
            with torch.no_grad():
                metrics = scores(predict(receiver, adapter(test_x)), test)
            records.append(
                {
                    "replicate": replicate,
                    "examples": count,
                    "method": "nonlinear",
                    "parameters_stored": sum(p.numel() for p in adapter.parameters()),
                    "selection": selection,
                    **metrics,
                }
            )
    return records


def run_group(width, split_seed, epochs, output):
    scenes = partitions(split_seed)
    train, validation, test = scenes
    messages, receivers, selected_epochs = {}, {}, {}
    for model_seed in MODEL_SEEDS:
        sender, receiver, _, fit = train_pair(
            width, model_seed, train, validation, epochs
        )
        with torch.no_grad():
            messages[model_seed] = tuple(sender(split) for split in scenes)
        receivers[model_seed] = receiver.requires_grad_(False)
        selected_epochs[model_seed] = fit["epoch"]
        output.mkdir(parents=True, exist_ok=True)
        torch.save(fit, output / f"model_{model_seed}.pt")
    orders = [
        torch.randperm(
            len(train), generator=generator(40_000 + 10 * split_seed + repeat)
        )
        for repeat in REPLICATES
    ]
    matrix, transfer = {}, []
    for source, x in messages.items():
        matrix[source] = {}
        for destination, receiver in receivers.items():
            with torch.no_grad():
                matrix[source][destination] = scores(predict(receiver, x[-1]), test)
            if source != destination:
                calibration = evaluate_calibration(
                    x, messages[destination], validation, test, receiver, width, orders
                )
                transfer.append(
                    {
                        "source": source,
                        "destination": destination,
                        "calibration": calibration,
                    }
                )
    return {
        "width": width,
        "split_seed": split_seed,
        "model_seeds": MODEL_SEEDS,
        "epochs": epochs,
        "selected_epochs": selected_epochs,
        "float32_payload_bits": 32 * width,
        "sender_parameters": sum(value.numel() for value in fit["sender"].values()),
        "receiver_parameters": sum(value.numel() for value in fit["receiver"].values()),
        "splits": dict(
            zip(("train", "validation", "test"), (s.tolist() for s in scenes))
        ),
        "calibration_orders": [order.tolist() for order in orders],
        "frozen_matrix": matrix,
        "transfer": transfer,
        "environment": environment(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS)
    parser.add_argument("--output", type=Path, default=Path("outputs/genesis-004"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    initialize(0)
    for width in args.widths:
        for split_seed in SPLIT_SEEDS:
            group = args.output / f"width_{width}_split_{split_seed}"
            result = run_group(width, split_seed, args.epochs, group)
            write_json(group / "metrics.json", result)
            print(f"Finished width {width}, split {split_seed}", flush=True)


if __name__ == "__main__":
    main()
