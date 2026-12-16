"""Genesis-005: randomized partnerships and frozen population compatibility."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from lcp.genesis import NUM_VALUES, Receiver, Sender, encode_scenes, majority_baseline
from lcp.genesis003 import fit_probe, loss, partitions, predict, scores
from lcp.genesis004 import REPLICATES, evaluate_calibration
from lcp.genesis_pair import SPLIT_SEEDS, WIDTHS
from lcp.repro import environment, generator, initialize, write_json

POPULATION = 5
MODEL_SEEDS = (101, 102, 103)
CONDITIONS = {
    "fixed": (False, False, False),
    "randomized": (True, False, False),
    "shared_latent": (True, True, False),
    "contrastive": (True, False, True),
    "shared_latent_contrastive": (True, True, True),
}
PRECISIONS = {"float32": torch.float32, "float16": torch.float16}
ALIGNMENT_WEIGHT = 0.1
TEMPERATURE = 0.2


def pairing_schedule(epochs, seed, held_out_shift):
    """Use shuffled blocks of perfect matchings with balanced exposure."""
    shifts = [shift for shift in range(POPULATION) if shift != held_out_shift]
    rng = generator(seed)
    schedule = [
        0,
        *[shifts[i + 1] for i in torch.randperm(len(shifts) - 1, generator=rng)],
    ]
    while len(schedule) < epochs:
        schedule.extend(shifts[i] for i in torch.randperm(len(shifts), generator=rng))
    return schedule[:epochs]


def agents(width, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Sender(width), Receiver(width)


def alignment_loss(messages, shared_latent, contrastive):
    """Match same-scene messages across senders using training scenes only."""
    penalty = messages.new_zeros(())
    if shared_latent:
        penalty = penalty + (messages - messages.mean(dim=0)).square().mean()
    if contrastive:
        normalized = F.normalize(messages, dim=-1)
        logits = normalized @ normalized.roll(1, dims=0).transpose(-1, -2)
        labels = torch.arange(messages.shape[1]).repeat(messages.shape[0])
        penalty = penalty + F.cross_entropy(logits.flatten(0, 1) / TEMPERATURE, labels)
    return ALIGNMENT_WEIGHT * penalty


def train_population(
    width, seed, train, validation, schedule, shared_latent, contrastive
):
    senders, receivers = zip(
        *(agents(width, seed * 100 + i) for i in range(POPULATION))
    )
    optimizers = [
        torch.optim.Adam([*sender.parameters(), *receiver.parameters()], lr=0.005)
        for sender, receiver in zip(senders, receivers)
    ]
    history = []
    best_losses = [float("inf")] * POPULATION
    selected = [None] * POPULATION
    for epoch, shift in enumerate(schedule, 1):
        for optimizer in optimizers:
            optimizer.zero_grad()
        messages = [sender(train) for sender in senders]
        # Summing the task losses gives each agent the same gradient scaling as
        # an independent pair. Every step uses each sender and receiver once.
        objective = sum(
            loss(receivers[(i + shift) % POPULATION], message, train)
            for i, message in enumerate(messages)
        )
        if shared_latent or contrastive:
            objective = objective + POPULATION * alignment_loss(
                torch.stack(messages), shared_latent, contrastive
            )
        objective.backward()
        for optimizer in optimizers:
            optimizer.step()
        with torch.no_grad():
            values = [
                loss(receiver, sender(validation), validation).item()
                for sender, receiver in zip(senders, receivers)
            ]
        history.append(values)
        for i, (sender, receiver) in enumerate(zip(senders, receivers)):
            if values[i] < best_losses[i]:
                best_losses[i] = values[i]
                selected[i] = {
                    "epoch": epoch,
                    "sender": deepcopy(sender.state_dict()),
                    "receiver": deepcopy(receiver.state_dict()),
                }
    for sender, receiver, fit in zip(senders, receivers, selected):
        sender.load_state_dict(fit["sender"])
        receiver.load_state_dict(fit["receiver"])
        sender.eval().requires_grad_(False)
        receiver.eval().requires_grad_(False)
    return senders, receivers, {"agents": selected, "validation_loss": history}


def freeze_messages(senders, scenes):
    with torch.no_grad():
        return [tuple(sender(split) for split in scenes) for sender in senders]


@torch.no_grad()
def compatibility(messages, receivers, test):
    return {
        precision: [
            [
                scores(predict(receiver, splits[-1].to(dtype).float()), test)
                for receiver in receivers
            ]
            for splits in messages
        ]
        for precision, dtype in PRECISIONS.items()
    }


def onboard_receiver(
    width, seed, training_messages, validation_messages, train, val, epochs
):
    """Train with one frozen incumbent sender and select on that same edge."""
    _, receiver = agents(width, seed)
    optimizer = torch.optim.Adam(receiver.parameters(), lr=0.005)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss(receiver, training_messages, train).backward()
        optimizer.step()
        with torch.no_grad():
            value = loss(receiver, validation_messages, val).item()
        if value < best:
            best, selected_epoch = value, epoch
            state = deepcopy(receiver.state_dict())
    receiver.load_state_dict(state)
    return receiver.eval().requires_grad_(False), {
        "epoch": selected_epoch,
        "receiver": state,
    }


def fixed_baselines(scenes, width, seed):
    train, validation, test = scenes
    # Three base-four digits fit in six bits. Decode from the same packed byte
    # that carries the code, and report both its information payload and storage.
    place_values = NUM_VALUES ** torch.arange(train.shape[1])
    packed = (test @ place_values).to(torch.uint8)
    symbolic = (packed.long()[:, None] // place_values) % NUM_VALUES
    projection = (
        torch.randn(encode_scenes(train).shape[-1], width, generator=generator(seed))
        / width**0.5
    )
    random_projection = {}
    for precision, dtype in PRECISIONS.items():
        features = [
            ((encode_scenes(split) @ projection).to(dtype).float()) for split in scenes
        ]
        decoder, selection = fit_probe(*features[:2], train, validation)
        random_projection[precision] = {
            **scores(predict(decoder, features[-1]), test),
            "selection": selection,
        }
    return {
        "no_message": majority_baseline(train, test),
        "uniform_chance_expected": {
            "attribute_accuracy": 1 / NUM_VALUES,
            "exact_scene_accuracy": NUM_VALUES ** -train.shape[1],
        },
        "symbolic": {**scores(symbolic, test), "code_bits": 6, "storage_bits": 8},
        "random_projection": random_projection,
    }


def calibration(messages, receivers, source, destination, scenes, width, orders):
    _, validation, test = scenes
    x, y = messages[source], messages[destination]
    receiver = receivers[destination]
    with torch.no_grad():
        zero = scores(predict(receiver, x[-1]), test)
    return {
        "source": source,
        "destination": destination,
        "zero_examples": {"paired_examples": 0, "validation_labels": 0, **zero},
        "fits": [
            {
                **row,
                "raw_calibration_latent_bits": 64 * width * row["examples"],
                "validation_labels": len(validation),
            }
            for row in evaluate_calibration(
                x, y, validation, test, receiver, width, orders
            )
        ],
    }


def run_group(width, split_seed, model_seed, epochs, output):
    scenes = partitions(split_seed)
    train, validation, test = scenes
    held_out_shift = 1 + (model_seed + split_seed) % (POPULATION - 1)
    schedule = pairing_schedule(epochs, model_seed, held_out_shift)
    orders = [
        torch.randperm(
            len(train), generator=generator(40_000 + 10 * split_seed + repeat)
        )
        for repeat in REPLICATES
    ]
    result = {
        "width": width,
        "split_seed": split_seed,
        "model_seed": model_seed,
        "agent_seeds": [model_seed * 100 + i for i in range(POPULATION)],
        "epochs": epochs,
        "held_out_shift": held_out_shift,
        "randomized_schedule": schedule,
        "splits": dict(
            zip(("train", "validation", "test"), [s.tolist() for s in scenes])
        ),
        "payload_bits": {
            name: torch.finfo(dtype).bits * width for name, dtype in PRECISIONS.items()
        },
        "calibration_orders": [order.tolist() for order in orders],
        "baselines": fixed_baselines(scenes, width, model_seed),
        "conditions": {},
        "environment": environment(),
    }
    initial_senders, initial_receivers = zip(
        *(agents(width, seed) for seed in result["agent_seeds"])
    )
    result["baselines"]["untrained"] = compatibility(
        freeze_messages(initial_senders, scenes), initial_receivers, test
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, (randomized, shared_latent, contrastive) in CONDITIONS.items():
        shifts = schedule if randomized else [0] * epochs
        senders, receivers, fit = train_population(
            width, model_seed, train, validation, shifts, shared_latent, contrastive
        )
        messages = freeze_messages(senders, scenes)
        condition = {
            "selected_epochs": [agent["epoch"] for agent in fit["agents"]],
            "pairing_matrix": [
                [
                    ("seen" if (j - i) % POPULATION in shifts else "held_out")
                    if randomized
                    else ("matched" if i == j else "independent_zero_shot")
                    for j in range(POPULATION)
                ]
                for i in range(POPULATION)
            ],
            "matrix": compatibility(messages, receivers, test),
        }
        if name in ("fixed", "randomized"):
            condition["calibration"] = calibration(
                messages, receivers, 0, held_out_shift, scenes, width, orders
            )
        if randomized:
            newcomer_seed = model_seed * 100 + POPULATION
            newcomer, newcomer_fit = onboard_receiver(
                width, newcomer_seed, *messages[0][:2], train, validation, epochs
            )
            condition["new_receiver"] = {
                "seed": newcomer_seed,
                "onboarding_sender": 0,
                "selected_epoch": newcomer_fit["epoch"],
                "matrix": compatibility(messages, (newcomer,), test),
            }
            fit["new_receiver"] = newcomer_fit
        torch.save(fit, output / f"{name}.pt")
        result["conditions"][name] = condition
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS)
    parser.add_argument("--split-seeds", nargs="+", type=int, default=SPLIT_SEEDS)
    parser.add_argument("--model-seeds", nargs="+", type=int, default=MODEL_SEEDS)
    parser.add_argument("--output", type=Path, default=Path("outputs/genesis-005"))
    args = parser.parse_args()
    if args.epochs < POPULATION:
        parser.error(
            f"--epochs must be at least {POPULATION} to cover all allowed matchings"
        )
    initialize(0)
    for width in args.widths:
        for split_seed in args.split_seeds:
            for model_seed in args.model_seeds:
                group = (
                    args.output / f"width_{width}_split_{split_seed}_model_{model_seed}"
                )
                result = run_group(width, split_seed, model_seed, args.epochs, group)
                write_json(group / "metrics.json", result)
                print(
                    f"Finished width {width}, split {split_seed}, model {model_seed}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
