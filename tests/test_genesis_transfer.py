import torch

from lcp.genesis import encode_scenes
from lcp.genesis003 import partitions
from lcp.genesis003_controls import identity_logits, measure
from lcp.genesis004 import REPLICATES, affine, procrustes, ridge, run_group
from lcp.genesis_pair import MODEL_SEEDS, train_pair
from lcp.repro import initialize


def test_raw_identity_arithmetic_matches_symbolic_structure():
    scenes = partitions(42)
    result = measure(
        [encode_scenes(split) for split in scenes], scenes, 31, identity_logits
    )
    assert result["arithmetic"]["learned"]["exact_scene_accuracy"] == 1
    assert result["arithmetic"]["no_edit"]["exact_scene_accuracy"] == 0
    assert result["distance"]["pearson"] > 0.97


def test_pair_initialization_independent_from_partition():
    initialize(0)
    _, _, initial_a, _ = train_pair(4, 101, *partitions(42)[:2], 1)
    _, _, initial_b, _ = train_pair(4, 101, *partitions(43)[:2], 1)
    _, _, initial_c, _ = train_pair(4, 102, *partitions(42)[:2], 1)
    assert torch.equal(initial_a.network[0].weight, initial_b.network[0].weight)
    assert not torch.equal(initial_a.network[0].weight, initial_c.network[0].weight)


def test_alignment_recovers_known_rotation_and_translation():
    source = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 3.0]])
    target = source @ torch.tensor([[0.0, -1.0], [1.0, 0.0]]) + torch.tensor([2.0, 5.0])
    weight, bias = procrustes(source, target, 0.0)
    assert torch.allclose(weight.T @ weight, torch.eye(2), atol=1e-6)
    assert torch.allclose(affine(source, weight, bias), target, atol=1e-6)
    weight, bias = ridge(source[:1], target[:1], 0.1)
    assert torch.equal(weight, torch.eye(2))
    assert torch.equal(affine(source[:1], weight, bias), target[:1])


def test_transfer_matrix_and_calibration_inventory(tmp_path, monkeypatch):
    initialize(0)
    monkeypatch.setattr("lcp.genesis004.MODEL_SEEDS", MODEL_SEEDS[:2])
    monkeypatch.setattr("lcp.genesis004.BUDGETS", (1, 32))
    result = run_group(4, 42, 2, tmp_path)
    assert result["float32_payload_bits"] == 128
    assert len(result["frozen_matrix"]) == 2
    assert all(len(row) == 2 for row in result["frozen_matrix"].values())
    assert len(result["transfer"]) == 2
    for pair in result["transfer"]:
        assert pair["source"] != pair["destination"]
        assert len(pair["calibration"]) == 2 * len(REPLICATES) * 3
    assert all(
        sorted(order) == list(range(36)) for order in result["calibration_orders"]
    )
