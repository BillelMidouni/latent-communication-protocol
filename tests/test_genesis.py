import pytest
import torch

from lcp.genesis import (
    Receiver,
    Sender,
    encode_scenes,
    evaluate,
    majority_baseline,
    make_scenes,
    run,
    split_scenes,
)


def test_all_combinations_are_unique():
    scenes = make_scenes()
    assert scenes.shape == (64, 3)
    assert len(torch.unique(scenes, dim=0)) == 64


def test_split_is_deterministic_and_disjoint():
    scenes = make_scenes()
    first = split_scenes(scenes, seed=42)
    second = split_scenes(scenes, seed=42)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert len(first[0]) == 48 and len(first[1]) == 16
    assert {tuple(x.tolist()) for x in first[0]}.isdisjoint(
        {tuple(x.tolist()) for x in first[1]}
    )


def test_shapes_and_metrics():
    scenes = make_scenes()[:5]
    assert encode_scenes(scenes).shape == (5, 12)
    sender = Sender(message_dim=5)
    receiver = Receiver(message_dim=5)
    assert sender(scenes).shape == (5, 5)
    assert receiver(sender(scenes)).shape == (5, 3, 4)
    for result in (evaluate(sender, receiver, scenes), majority_baseline(scenes, scenes)):
        assert 0.0 <= result["attribute_accuracy"] <= 1.0
        assert 0.0 <= result["exact_scene_accuracy"] <= 1.0


def test_smoke_train_is_reproducible():
    a = run(epochs=3, seed=12, verbose=False)
    b = run(epochs=3, seed=12, verbose=False)
    assert a == b


def test_invalid_training_parameters():
    with pytest.raises(ValueError):
        run(epochs=0, verbose=False)
