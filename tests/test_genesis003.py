import json
from xml.etree import ElementTree

import pytest
import torch

from lcp.genesis import Receiver, Sender, make_scenes
from lcp.genesis003 import (
    SEEDS,
    arithmetic,
    distance_correlation,
    partitions,
    predict,
    quantize,
    run,
    scores,
)


@pytest.mark.parametrize("seed", SEEDS)
def test_partitions_are_disjoint_and_complete(seed):
    splits = partitions(seed)
    assert [len(split) for split in splits] == [36, 12, 16]
    assert set(map(tuple, torch.cat(splits).tolist())) == set(
        map(tuple, make_scenes().tolist())
    )
    assert all(torch.equal(a, b) for a, b in zip(splits, partitions(seed)))


@pytest.mark.parametrize("bits", (1, 2, 3, 4, 8))
def test_uniform_quantizer(bits):
    levels = (1 << bits) - 1
    x = torch.linspace(-1, 1, 301)
    symbols, reconstruction = quantize(x, bits)
    assert symbols.dtype == torch.long
    assert (symbols.min().item(), symbols.max().item()) == (0, levels)
    assert (x - reconstruction).abs().max() <= 1 / levels + 1e-6


def test_arithmetic_recovers_additive_ground_truth():
    scenes = make_scenes()
    train, test = scenes[scenes[:, 2] < 2], scenes[scenes[:, 2] >= 2]

    def receiver(features):
        return -(features[..., None] - torch.arange(4)).square()

    result = arithmetic(
        receiver,
        train.float(),
        train,
        test.float(),
        test,
        torch.Generator().manual_seed(7),
    )
    assert result["eligible_edits"] == 32 * 6
    assert result["learned"]["exact_scene_accuracy"] == 1
    assert result["no_edit"]["edited_attribute_accuracy"] == 0
    assert result["same_norm_random"]["exact_scene_accuracy"] < 1


def test_distance_correlation_matches_one_hot_geometry():
    scenes = make_scenes()[::3]
    messages = torch.nn.functional.one_hot(scenes, 4).flatten(1).float()
    # L1 one-hot distance is 2x Hamming; Euclidean distance is its square root.
    result = distance_correlation(messages, scenes, torch.Generator().manual_seed(42))
    assert result["pearson"] > 0.97
    assert result["permutation_p"] == 0.001


def test_run_checkpoint_round_trip_and_outputs(tmp_path):
    result = run(4, 42, 3, tmp_path)
    assert json.loads((tmp_path / "metrics.json").read_text()) == result
    assert (
        len(
            list(
                ElementTree.parse(tmp_path / "pca.svg").iter(
                    "{http://www.w3.org/2000/svg}circle"
                )
            )
        )
        == 16 * 3 + 4
    )
    checkpoint = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert checkpoint["epoch"] == 1 + result["validation_loss_by_epoch"].index(
        min(result["validation_loss_by_epoch"])
    )
    sender, receiver = Sender(4), Receiver(4)
    sender.load_state_dict(checkpoint["sender"])
    receiver.load_state_dict(checkpoint["receiver"])
    test = checkpoint["splits"]["test"]
    assert scores(predict(receiver, sender(test)), test) == result["trained"]
    assert result["noise"]["scores"]["0"] == result["trained"]
    assert [entry["bits_per_scene"] for entry in result["quantization"]] == [
        4,
        8,
        12,
        16,
        32,
    ]
