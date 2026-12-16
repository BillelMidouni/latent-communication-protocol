"""Genesis-003 controls for source geometry and changes due to training."""

import argparse
from pathlib import Path

import torch

from lcp.genesis import INPUT_DIM, NUM_ATTRIBUTES, NUM_VALUES, encode_scenes
from lcp.genesis003 import (
    arithmetic,
    distance_correlation,
    fit_probe,
    partitions,
    predict,
    scores,
)
from lcp.genesis_pair import MODEL_SEEDS, SPLIT_SEEDS, WIDTHS, train_pair
from lcp.repro import environment, generator, initialize, write_json


@torch.no_grad()
def measure(features, scenes, rng_seed, decoder=None):
    train, validation, test = scenes
    train_z, val_z, test_z = features
    if decoder is None:
        decoder, selection = fit_probe(train_z, val_z, train, validation)
    else:
        selection = {}
    return {
        "width": train_z.shape[-1],
        "readout": {**selection, **scores(predict(decoder, test_z), test)},
        "distance": distance_correlation(test_z, test, generator(rng_seed)),
        "arithmetic": arithmetic(
            decoder, train_z, train, test_z, test, generator(rng_seed + 1)
        ),
    }


def identity_logits(messages):
    return messages.reshape(-1, NUM_ATTRIBUTES, NUM_VALUES)


def run(epochs, output):
    initialize(0)
    records = []
    for split_seed in SPLIT_SEEDS:
        scenes = partitions(split_seed)
        raw = [encode_scenes(split) for split in scenes]
        diagnostic_seed = 10_000 + split_seed
        records.append(
            {
                "split_seed": split_seed,
                "model_seed": None,
                "architecture_width": None,
                "conditions": {
                    "one_hot_identity": measure(
                        raw, scenes, diagnostic_seed, identity_logits
                    )
                },
            }
        )
        for width in WIDTHS:
            for model_seed in MODEL_SEEDS:
                sender, _, initial, fit = train_pair(
                    width, model_seed, *scenes[:2], epochs
                )
                projection = torch.randn(
                    INPUT_DIM, width, generator=generator(20_000 + model_seed)
                )
                projection /= width**0.5
                with torch.no_grad():
                    conditions = {
                        "gaussian_linear": [x @ projection for x in raw],
                        "untrained_sender": [initial(x) for x in scenes],
                        "trained_sender": [sender(x) for x in scenes],
                    }
                    measured = {
                        name: measure(features, scenes, diagnostic_seed)
                        for name, features in conditions.items()
                    }
                records.append(
                    {
                        "split_seed": split_seed,
                        "model_seed": model_seed,
                        "architecture_width": width,
                        "selected_epoch": fit["epoch"],
                        "conditions": measured,
                    }
                )
    result = {
        "environment": environment(),
        "epochs": epochs,
        "records": records,
        "splits": {
            seed: dict(
                zip(
                    ("train", "validation", "test"),
                    (x.tolist() for x in partitions(seed)),
                )
            )
            for seed in SPLIT_SEEDS
        },
    }
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/genesis-003-controls.json")
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args.epochs, args.output)


if __name__ == "__main__":
    main()
