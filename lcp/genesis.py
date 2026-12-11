"""Genesis-001: continuous learned communication of synthetic scene attributes.

The sender observes a one-hot scene with three categorical attributes. The receiver
gets only a continuous message and predicts all attributes. Entire compositions are
held out of training to evaluate limited compositional generalization.
"""

from __future__ import annotations

import argparse
import json
import random

import torch
from torch import nn
from torch.nn import functional as F


NUM_VALUES = 4
NUM_ATTRIBUTES = 3
INPUT_DIM = NUM_VALUES * NUM_ATTRIBUTES


def make_scenes(num_values: int = NUM_VALUES) -> torch.Tensor:
    """All combinations of three attribute values (N, 3), no linguistic labels."""
    return torch.cartesian_prod(*[torch.arange(num_values)] * NUM_ATTRIBUTES)


def split_scenes(
    scenes: torch.Tensor, *, seed: int = 42, train_fraction: float = 0.75
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic, disjoint combination holdout."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(scenes), generator=generator)
    count = int(len(scenes) * train_fraction)
    return scenes[perm[:count]], scenes[perm[count:]]


def encode_scenes(scenes: torch.Tensor, num_values: int = NUM_VALUES) -> torch.Tensor:
    return F.one_hot(scenes, num_classes=num_values).flatten(start_dim=-2).float()


class Sender(nn.Module):
    def __init__(self, message_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(INPUT_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, message_dim),
            nn.Tanh(),
        )

    def forward(self, scenes: torch.Tensor) -> torch.Tensor:
        return self.network(encode_scenes(scenes))


class Receiver(nn.Module):
    def __init__(self, message_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(message_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, INPUT_DIM),
        )

    def forward(self, messages: torch.Tensor) -> torch.Tensor:
        return self.network(messages).reshape(-1, NUM_ATTRIBUTES, NUM_VALUES)


@torch.no_grad()
def evaluate(sender: Sender, receiver: Receiver, scenes: torch.Tensor) -> dict[str, float]:
    sender.eval()
    receiver.eval()
    logits = receiver(sender(scenes))
    predictions = logits.argmax(dim=-1)
    return {
        "attribute_accuracy": float((predictions == scenes).float().mean().item()),
        "exact_scene_accuracy": float((predictions == scenes).all(dim=-1).float().mean().item()),
        "loss": float(
            F.cross_entropy(logits.reshape(-1, NUM_VALUES), scenes.reshape(-1)).item()
        ),
    }


def majority_baseline(train: torch.Tensor, test: torch.Tensor) -> dict[str, float]:
    """A receiver that gets no message and always guesses training-set modes."""
    modes = torch.stack(
        [torch.bincount(train[:, i], minlength=NUM_VALUES).argmax() for i in range(NUM_ATTRIBUTES)]
    )
    predictions = modes.expand_as(test)
    return {
        "attribute_accuracy": float((predictions == test).float().mean().item()),
        "exact_scene_accuracy": float((predictions == test).all(dim=-1).float().mean().item()),
    }


def run(
    *, epochs: int = 30, seed: int = 42, message_dim: int = 8,
    learning_rate: float = 0.005, hidden_dim: int = 64, verbose: bool = True
) -> dict:
    if epochs < 1 or message_dim < 1 or hidden_dim < 1 or learning_rate <= 0:
        raise ValueError("Invalid training hyperparameters")

    random.seed(seed)
    torch.manual_seed(seed)
    # CPU-only baseline avoids differences due to GPU hardware and kernels.
    scenes = make_scenes()
    train, test = split_scenes(scenes, seed=seed)
    sender = Sender(message_dim=message_dim, hidden_dim=hidden_dim)
    receiver = Receiver(message_dim=message_dim, hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(
        list(sender.parameters()) + list(receiver.parameters()), lr=learning_rate
    )
    initial = evaluate(sender, receiver, test)
    baseline = majority_baseline(train, test)

    for epoch in range(1, epochs + 1):
        sender.train()
        receiver.train()
        optimizer.zero_grad()
        logits = receiver(sender(train))
        loss = F.cross_entropy(logits.reshape(-1, NUM_VALUES), train.reshape(-1))
        loss.backward()
        optimizer.step()
        if verbose and (epoch == 1 or epoch == epochs or epoch % 10 == 0):
            print(json.dumps({"epoch": epoch, "train_loss": round(float(loss.item()), 6),
                              **evaluate(sender, receiver, test)}))

    return {
        "experiment": "Genesis-001", "seed": seed, "epochs": epochs,
        "message_dim": message_dim, "train_scenes": len(train), "test_scenes": len(test),
        "no_message_baseline": baseline, "untrained": initial,
        "trained": evaluate(sender, receiver, test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--message-dim", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--hidden-dim", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(run(epochs=args.epochs, seed=args.seed, message_dim=args.message_dim,
                         learning_rate=args.learning_rate, hidden_dim=args.hidden_dim),
                     indent=2))


if __name__ == "__main__":
    main()
