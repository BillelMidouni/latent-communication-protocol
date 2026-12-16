from collections import Counter

import torch

from lcp.genesis import Receiver, Sender
from lcp.genesis003 import partitions
from lcp.genesis005 import (
    POPULATION,
    compatibility,
    freeze_messages,
    pairing_schedule,
    run_group,
)
from lcp.genesis_pair import train_pair
from lcp.repro import initialize


def test_partner_schedule_balances_exposure_and_withholds_edges():
    for held_out in range(1, POPULATION):
        shifts = pairing_schedule(60, 101, held_out)
        assert shifts == pairing_schedule(60, 101, held_out)
        assert shifts[0] == 0
        assert Counter(shifts) == {i: 15 for i in range(POPULATION) if i != held_out}
        for start in range(0, len(shifts), POPULATION - 1):
            assert len(set(shifts[start : start + POPULATION - 1])) == POPULATION - 1


def test_frozen_population_and_independent_transfer(tmp_path, monkeypatch):
    initialize(0)
    monkeypatch.setattr("lcp.genesis004.BUDGETS", (1,))
    result = run_group(4, 42, 101, 5, tmp_path)
    scenes = partitions(42)
    held_out = result["held_out_shift"]
    conditions = result["conditions"]
    for name in ("fixed", "randomized"):
        saved = torch.load(tmp_path / f"{name}.pt", weights_only=True)
        senders, receivers = [], []
        for agent in saved["agents"]:
            sender, receiver = Sender(4), Receiver(4)
            sender.load_state_dict(agent["sender"])
            receiver.load_state_dict(agent["receiver"])
            senders.append(sender)
            receivers.append(receiver)
        assert (
            compatibility(freeze_messages(senders, scenes), receivers, scenes[-1])
            == (conditions[name]["matrix"])
        )
        expected = "held_out" if name == "randomized" else "independent_zero_shot"
        assert conditions[name]["pairing_matrix"][0][held_out] == expected
        curve = conditions[name]["calibration"]
        assert (
            curve["zero_examples"]["exact_scene_accuracy"]
            == (
                conditions[name]["matrix"]["float32"][0][held_out][
                    "exact_scene_accuracy"
                ]
            )
        )
        assert curve["fits"][0]["validation_labels"] == len(scenes[1])
    independent, _, _, _ = train_pair(4, result["agent_seeds"][0], *scenes[:2], 5)
    fixed = torch.load(tmp_path / "fixed.pt", weights_only=True)
    for key, value in independent.state_dict().items():
        assert torch.equal(fixed["agents"][0]["sender"][key], value)
