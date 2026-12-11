"""Run pretrained LCP sender and receiver in separately spawned processes."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from lcp.adapters.base import ChannelSpec
from lcp.adapters.llm import Compressor, FrozenLM, channel_value, decode_value
from lcp.genesis007 import ANSWERS, paired_examples
from lcp.network import LatentChannel
from lcp.protocol.serialization import from_tensor, to_tensor
from lcp.protocol.transport import PipeTransport


def setup(bundle, device):
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    record = json.loads((bundle / "adapter.json").read_text())
    config = record["channel"]
    spec = ChannelSpec(
        record["space"],
        config["kind"],
        "prefix-v1",
        (config["slots"], config["width"]),
        config["dtype"],
    )
    model = FrozenLM(*record["model"], device)
    weights = load_file(bundle / "adapter.safetensors")
    return model, config, weights, spec


def load_adapter(module, weights, device):
    module.load_state_dict(weights)
    return module.to(device).eval()


def sender(connection, bundle, private_context, device):
    with connection, torch.no_grad():
        lm, config, weights, spec = setup(bundle, device)
        compressor = load_adapter(
            Compressor(lm.hidden_size, *spec.shape, config["kind"]),
            weights,
            device,
        )
        with patch.object(
            lm.model, "generate", side_effect=AssertionError("sender generated text")
        ) as audit:
            hidden, mask = lm.hidden([private_context], config["layer"])
            payload = channel_value(compressor(hidden, mask)[0], spec.dtype)
            frame_bytes = LatentChannel(PipeTransport(connection)).send(
                from_tensor(
                    payload,
                    space=spec.space,
                    encoder=spec.encoder,
                    adapter=spec.adapter,
                )
            )
        print(
            json.dumps(
                {"frame_bytes": frame_bytes, "sender_generate_calls": audit.call_count}
            ),
            flush=True,
        )


def receiver(connection, bundle, query, device):
    with connection, torch.no_grad():
        lm, _, weights, spec = setup(bundle, device)
        decoder = load_adapter(
            torch.nn.Linear(spec.shape[1], lm.hidden_size), weights, device
        )
        message = LatentChannel(PipeTransport(connection)).receive()
        spec.validate(message)
        prefix = decoder(decode_value(to_tensor(message)).to(device).unsqueeze(0))
        logits = lm.answer_logits([query], lm.answer_ids(ANSWERS), prefix)
        print(
            json.dumps(
                {
                    "answer": ANSWERS[int(logits.argmax())],
                    "payload_bytes": len(message.payload),
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--example", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    record = json.loads((args.bundle / "metrics.json").read_text())
    sample = paired_examples(2, record["config"]["task"], 2, record["data_seeds"][2])[
        args.example
    ]
    context = mp.get_context("spawn")
    read, write = context.Pipe(duplex=False)
    receive_process = context.Process(
        target=receiver,
        args=(read, args.bundle / "runtime" / "receiver", sample.query, args.device),
    )
    send_process = context.Process(
        target=sender,
        args=(write, args.bundle / "runtime" / "sender", sample.context, args.device),
    )
    started = perf_counter()
    receive_process.start()
    send_process.start()
    read.close()
    write.close()
    try:
        for process in (send_process, receive_process):
            process.join(timeout=120)
            if process.exitcode != 0:
                raise RuntimeError(
                    f"{process.name} failed or timed out (exit={process.exitcode})"
                )
    finally:
        for process in (send_process, receive_process):
            if process.is_alive():
                process.terminate()
            process.join()
    print(
        json.dumps(
            {
                "expected": str(sample.answer),
                "cold_wall_seconds": perf_counter() - started,
            }
        )
    )


if __name__ == "__main__":
    main()
