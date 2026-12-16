"""Cortex-001: train and intervene on small relational Transformers."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from lcp.cortex.data import make_graphs, verify_disjoint
from lcp.cortex.diagnostics import (
    bag_baseline,
    baselines,
    head_selection,
    interventions,
    model_inputs,
    probes,
    traces,
)
from lcp.cortex.model import GraphTransformer
from lcp.repro import environment, generator, initialize, write_json

MODEL_SEEDS = (201, 202, 203)
DATA_SEEDS = {"train": 601, "validation": 602, "test": 603, "longer": 604}


@torch.no_grad()
def validation_loss(model, batch):
    total = 0
    for indices in torch.arange(len(batch)).split(128):
        section = batch.subset(indices)
        total += F.binary_cross_entropy_with_logits(
            model(*model_inputs(section)),
            section.labels.flatten().float(),
            reduction="sum",
        ).item()
    return total / batch.labels.numel()


def train_model(train, validation, seed, epochs):
    initialize(seed)
    model = GraphTransformer()
    initial = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    shuffle = generator(seed + 5000)
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        train_total = 0.0
        for indices in torch.randperm(len(train), generator=shuffle).split(64):
            batch = train.subset(indices)
            optimizer.zero_grad()
            logits = model(*model_inputs(batch))
            objective = F.binary_cross_entropy_with_logits(
                logits, batch.labels.flatten().float()
            )
            objective.backward()
            optimizer.step()
            train_total += objective.item() * batch.labels.numel()
        value = validation_loss(model, validation)
        history.append(
            {"train_bce": train_total / train.labels.numel(), "validation_bce": value}
        )
        if value < best:
            best, selected_epoch = value, epoch
            selected = deepcopy(model.state_dict())
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Seed {seed}, epoch {epoch}, validation BCE {value:.4f}", flush=True)
    model.load_state_dict(selected)
    return model.eval(), initial.eval(), selected_epoch, history


@torch.no_grad()
def analyze(model, initial, datasets, output):
    train, validation = datasets["train"], datasets["validation"]
    selected = head_selection(model, validation)
    evaluations = {name: datasets[name] for name in ("test", "longer")}
    patch_results = {
        name: interventions(model, batch, selected, DATA_SEEDS[name] + 9000)
        for name, batch in evaluations.items()
    }
    probe_results = {}
    for key, encoder in (("trained", model), ("untrained", initial)):
        probe_results[key] = probes(
            (traces(encoder, train), train),
            (traces(encoder, validation), validation),
            {
                name: (traces(encoder, batch), batch)
                for name, batch in evaluations.items()
            },
        )

    # Save complete instrumented tensors and inputs for a fixed subset of each
    # evaluation split. Aggregates above use every family in each split.
    snapshots = {}
    for name, batch in evaluations.items():
        subset = batch.subset(slice(0, 12))
        inputs = model_inputs(subset)
        logits, states = model(*inputs, record=True)
        snapshots[name] = {
            "edges": subset.edges,
            "query": subset.query,
            "task": subset.task,
            "hops": subset.hops,
            "trace": subset.trace,
            "labels": subset.labels,
            "proof": subset.proof,
            "foil": subset.foil,
            "changed": subset.changed,
            "logits": logits,
            **states,
        }
    torch.save(snapshots, output / "activations.pt")
    return {
        "selected_heads": selected,
        "interventions": patch_results,
        "probes": probe_results,
    }


def run(epochs, train_families, eval_families, output):
    initialize(0)
    datasets = {
        name: make_graphs(
            seed,
            train_families if name == "train" else eval_families,
            (5, 6) if name == "longer" else (2, 3, 4),
        )
        for name, seed in DATA_SEEDS.items()
    }
    verify_disjoint(datasets.values())
    evaluations = {name: datasets[name] for name in ("test", "longer")}
    data_results = {
        "environment": environment(),
        "data_seeds": DATA_SEEDS,
        "epochs": epochs,
        "train_families": train_families,
        "evaluation_families": eval_families,
        "baselines": {name: baselines(batch) for name, batch in datasets.items()},
        "bag_of_entities": bag_baseline(
            datasets["train"], datasets["validation"], evaluations
        ),
    }
    write_json(output / "data.json", data_results)

    for seed in MODEL_SEEDS:
        model, initial, selected_epoch, history = train_model(
            datasets["train"], datasets["validation"], seed, epochs
        )
        directory = output / f"model_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "seed": seed,
                "selected_epoch": selected_epoch,
                "data_seeds": DATA_SEEDS,
            },
            directory / "checkpoint.pt",
        )
        result = {
            "model_seed": seed,
            "parameters": sum(p.numel() for p in model.parameters()),
            "selected_epoch": selected_epoch,
            "history": history,
            **analyze(model, initial, datasets, directory),
        }
        write_json(directory / "metrics.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-families", type=int, default=1536)
    parser.add_argument("--eval-families", type=int, default=192)
    parser.add_argument("--output", type=Path, default=Path("outputs/cortex-001"))
    args = parser.parse_args()
    if args.epochs < 1 or min(args.train_families, args.eval_families) < 6:
        parser.error("Use positive epochs and at least six graph families per split")
    run(args.epochs, args.train_families, args.eval_families, args.output)


if __name__ == "__main__":
    main()
