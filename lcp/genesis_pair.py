"""Independent initialization and validation-only selection for scene channels."""

from copy import deepcopy

import torch

from lcp.genesis import Receiver, Sender
from lcp.genesis003 import loss

WIDTHS = (4, 8, 32)
SPLIT_SEEDS = (42, 43)
MODEL_SEEDS = (101, 102, 103, 104, 105)


def train_pair(width, model_seed, train, validation, epochs):
    """Fit one pair without access to test scenes and retain its initial sender."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        sender, receiver = Sender(width), Receiver(width)
    initial = deepcopy(sender).eval()
    optimizer = torch.optim.Adam(
        [*sender.parameters(), *receiver.parameters()], lr=0.005
    )
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss(receiver, sender(train), train).backward()
        optimizer.step()
        with torch.no_grad():
            validation_loss = loss(receiver, sender(validation), validation).item()
        history.append(validation_loss)
        if validation_loss < best:
            best = validation_loss
            selected = {
                "epoch": epoch,
                "sender": deepcopy(sender.state_dict()),
                "receiver": deepcopy(receiver.state_dict()),
            }
    sender.load_state_dict(selected["sender"])
    receiver.load_state_dict(selected["receiver"])
    return (
        sender.eval(),
        receiver.eval(),
        initial,
        {**selected, "validation_loss": history},
    )
