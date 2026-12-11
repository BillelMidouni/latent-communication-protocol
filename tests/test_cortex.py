import pytest
import torch

from lcp.cortex.data import EDGE_SLOTS, make_graphs, verify_disjoint
from lcp.cortex.diagnostics import (
    bag_features,
    baselines,
    head_selection,
    interventions,
    model_inputs,
    probes,
    traces,
)
from lcp.cortex.model import HEADS, LAYERS, GraphTransformer
from lcp.repro import initialize


@pytest.mark.parametrize("hops", [(2, 3, 4), (5, 6)])
def test_graph_counterfactuals_have_checked_labels_and_match_marginals(hops):
    graphs = make_graphs(604, 192, hops)
    changed = (graphs.edges[:, 0] != graphs.edges[:, 1]).any(-1)
    assert torch.equal(changed, graphs.changed)
    assert torch.all(changed.sum(-1) == 2)
    assert baselines(graphs)["breadth_first_search"]["accuracy"] == 1
    features = bag_features(graphs)
    assert torch.equal(features[0::2], features[1::2])
    assert graphs.edges.shape[-2] == EDGE_SLOTS
    verify_disjoint((graphs, make_graphs(605, 192, hops)))
    with pytest.raises(ValueError, match="Duplicate"):
        verify_disjoint((graphs, graphs))


def test_activation_patching_boundary_and_layer_probes():
    initialize(2)
    train, val, test = [make_graphs(seed, 12, (2, 3, 4)) for seed in (1, 2, 3)]
    model = GraphTransformer().eval()
    logits, recorded = model(*model_inputs(test), record=True)
    assert len(recorded["residual"]) == LAYERS + 1
    assert recorded["attention"][0].shape == (24, HEADS, EDGE_SLOTS + 1, EDGE_SLOTS + 1)
    assert torch.allclose(
        recorded["attention"][0].sum(-1), torch.ones(24, HEADS, EDGE_SLOTS + 1)
    )
    with torch.no_grad():
        results = interventions(model, test, head_selection(model, val), 31)
    expected = (logits[0::2] - logits[1::2]).mean().item()
    assert results["patching"][0]["changed_edges"][
        "restore_logit_change"
    ] == pytest.approx(expected)
    assert results["patching"][-1]["query"]["restore_logit_change"] == pytest.approx(
        expected
    )
    assert results["patching"][0]["random_edges"][
        "restore_logit_change"
    ] == pytest.approx(0)
    result = probes(
        (traces(model, train), train),
        (traces(model, val), val),
        {"test": (traces(model, test), test)},
    )
    assert len(result["hop_3_entity"]) == LAYERS + 1
    assert result["label"][0]["evaluation"]["test"]["correct"] == 12
