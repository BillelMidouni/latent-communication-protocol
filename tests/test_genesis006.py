import random

import pytest
import torch

from lcp.genesis006 import (
    NODES,
    Propagation,
    distributed_observations,
    graphs,
    ring_mask,
)


@pytest.mark.parametrize("agents", [2, 3, 5])
@pytest.mark.parametrize("task,ceiling", [("parity", 0.5), ("composition", 1 / 3)])
def test_exact_private_information_limit(agents, task, ceiling):
    _, _, _, _, limits = distributed_observations(agents, task)
    assert limits == [ceiling] * agents


def test_partitioned_graph_requires_cross_agent_messages():
    edges, source, target, labels, _, _ = graphs(16, 5, 5, 1, 4)
    whole_network = torch.ones(5, 5, dtype=torch.bool)
    model = Propagation(5, False)
    projection = torch.eye(NODES)
    prediction = model(
        edges, source, target, [whole_network] * 5, "symbolic", 2, projection
    )
    isolated = model(
        edges, source, target, [whole_network] * 5, "no_message", 2, projection
    )
    assert torch.equal((prediction[:, 0] > 0).long(), labels)
    assert not (isolated > 0).any()


def test_training_router_excludes_held_out_dyad():
    rng = random.Random(12)
    for held_out in (False, True):
        for _ in range(10):
            mask = ring_mask(5, rng, held_out)
            assert bool(mask[0, 1]) == held_out
            assert torch.equal(mask, mask.T)
            assert (mask.sum(1) == 3).all()
