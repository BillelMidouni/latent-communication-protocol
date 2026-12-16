"""Frozen Genesis-007 cross-family codec stress test."""

import json
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from lcp.genesis007 import ANSWERS, MODELS, Compressor, FrozenLM, paired_examples
from lcp.genesis008 import OUT, wire


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    sender, receiver = [FrozenLM(*MODELS[k], "cpu") for k in ("qwen", "smollm")]
    ids = receiver.answer_ids(ANSWERS)
    comp = Compressor(sender.hidden_size, 2, 128, "attention")
    dec = torch.nn.Linear(128, receiver.hidden_size)
    for role, module in (("sender", comp), ("receiver", dec)):
        module.load_state_dict(
            load_file(
                f"outputs/genesis-007-smollm-revised/runtime/{role}/adapter.safetensors"
            )
        )
    rows = []
    with patch.object(sender.model, "generate", side_effect=AssertionError):
        for seed in range(811, 816):
            ex = paired_examples(2, "retrieval", 8, seed)
            queries = [e.query for e in ex]
            z = comp(
                *sender.hidden(
                    [f"File {seed}-{i // 2}. {e.context}" for i, e in enumerate(ex)], -1
                )
            )
            order = torch.randperm(8, generator=torch.Generator().manual_seed(seed))
            for bits in (32, 16, 8, 4):
                for kind in ("vector", "tensor", "factor", "wide"):
                    if kind == "wide" and bits >= 16:
                        continue
                    batch = [wire(v, kind, bits) for v in z]
                    prefix = dec(torch.stack([a for a, _, _ in batch]))
                    predictions = []
                    for ix in (torch.arange(8), order, torch.arange(8) ^ 1):
                        predictions.append(
                            receiver.answer_logits(queries, ids, prefix[ix])
                            .argmax(-1)
                            .tolist()
                        )
                    rows.append(
                        {
                            "seed": seed,
                            "bits": bits,
                            "kind": kind,
                            "payload": batch[0][1],
                            "frame": batch[0][2],
                            "labels": [e.answer for e in ex],
                            "predictions": predictions,
                            "shuffle": order.tolist(),
                        }
                    )
            (OUT / "llm.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
