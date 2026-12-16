import pytest
import torch

from lcp.adapters.llm import Compressor, FrozenLM
from lcp.genesis007 import TASKS, paired_examples
from lcp.protocol.serialization import decode, encode, from_tensor, to_tensor


@pytest.mark.parametrize("task", TASKS)
def test_public_query_cannot_distinguish_counterfactual_pair(task):
    for split in range(3):
        data = paired_examples(split, task, 16, 841 + split)
        for lower, upper in zip(data[::2], data[1::2]):
            assert lower.query == upper.query
            assert lower.context != upper.context
            assert (lower.answer, upper.answer) == (0, 1)


@pytest.mark.parametrize("kind", ["linear", "mlp", "mean", "attention", "random"])
def test_padding_does_not_change_encoded_payload(kind):
    torch.manual_seed(7)
    compressor = Compressor(5, 2, 8, kind)
    hidden = torch.randn(1, 3, 5)
    padded = torch.cat((hidden, torch.randn(1, 2, 5)), dim=1)
    first = compressor(hidden, torch.tensor([[1, 1, 1]]))
    second = compressor(padded, torch.tensor([[1, 1, 1, 0, 0]]))
    torch.testing.assert_close(first, second)
    wire = from_tensor(first[0], space="tiny", encoder=kind, adapter="prefix-v1")
    torch.testing.assert_close(to_tensor(decode(encode(wire))), first[0])


def test_frozen_receiver_propagates_prefix_gradients():
    transformers = pytest.importorskip("transformers")
    receiver = FrozenLM.__new__(FrozenLM)
    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
    )
    receiver.model = transformers.LlamaForCausalLM(config).eval().requires_grad_(False)
    receiver.tokenize = lambda prompts: transformers.BatchEncoding(
        {
            "input_ids": torch.tensor([[1, 2], [4, 3]]),
            "attention_mask": torch.ones(2, 2, dtype=torch.long),
        }
    )
    decoder = torch.nn.Linear(8, 16)
    logits = receiver.answer_logits(["a", "b"], [5, 6], decoder(torch.randn(2, 3, 8)))
    logits.square().mean().backward()
    assert decoder.weight.grad.norm() > 0
    assert all(p.grad is None for p in receiver.model.parameters())


def test_deployment_files_exclude_experimental_metadata(tmp_path):
    import json

    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    from lcp.genesis007 import export_adapters

    weights = {"compressor.weight": torch.ones(3), "decoder.weight": torch.zeros(3)}
    models = {
        "sender": ["model-a", "revision-a"],
        "receiver": ["model-b", "revision-b"],
    }
    config = {
        "kind": "linear",
        "slots": 2,
        "width": 64,
        "dtype": "float32",
        "layer": -1,
        "seed": 781,
        "task": "retrieval",
    }
    space = export_adapters(tmp_path, weights, models, config)
    for role, name in (("sender", "compressor"), ("receiver", "decoder")):
        record = json.loads((tmp_path / role / "adapter.json").read_text())
        assert record["space"] == space
        assert record["model"] == models[role]
        assert set(record) == {"space", "model", "channel"}
        assert set(record["channel"]) == {"kind", "slots", "width", "dtype", "layer"}
        adapter = load_file(tmp_path / role / "adapter.safetensors")
        assert list(adapter) == ["weight"]
        torch.testing.assert_close(adapter["weight"], weights[f"{name}.weight"])
