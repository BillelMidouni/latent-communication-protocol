"""Private-evidence transfer between frozen pretrained causal language models."""

import argparse
import hashlib
import json
import random
import resource
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn

from lcp.adapters.llm import Compressor, FrozenLM, channel_value, decode_value
from lcp.protocol.serialization import encode, from_tensor
from lcp.repro import environment, write_json

MODELS = {
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "smollm": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    ),
    "llama": (
        "meta-llama/Llama-3.2-1B-Instruct",
        "9213176726f574b556790deb65791e0c5aa438b6",
    ),
}
ANSWERS = ("0", "1")
TASKS = ("retrieval", "binding", "counterfactual", "relation", "multi", "long")


@dataclass(frozen=True)
class Example:
    context: str
    query: str
    answer: int


def paired_examples(split, task, count, seed):
    if count < 2 or count % 2:
        raise ValueError("split size must be positive and even")
    rng = random.Random(seed)
    template = (
        "Case file. {}",
        "Recorded observations follow. {}",
        "Archive excerpt. {}",
    )[split]
    result = []
    for _ in range(count // 2):
        names = [f"R{split}{rng.getrandbits(44):011x}" for _ in range(3)]
        a, b, c = names
        other = rng.randrange(2)
        query = "What is the recorded code?"
        distractors = ""
        if task == "long":
            distractors = " ".join(
                f"Inventory entry {index} contains {rng.randrange(10, 99)} units."
                for index in range(24)
            )
        for value in (0, 1):
            evidence = f"The recorded code is {value}."
            if task == "binding":
                evidence = f"{b} has code {other}. {a} has code {value}."
                query = f"What code belongs to {a}?"
            elif task == "counterfactual":
                evidence = f"The actual code is {other}. In the alternate scenario the code is {value}."
                query = "What code applies in the alternate scenario?"
            elif task == "relation":
                if split == 0:
                    links, target = f"{a} points to {b}.", b
                elif split == 1:
                    links, target = f"{a} points to {b}. {b} points to {c}.", c
                else:
                    links, target = f"{a} points to {c}. {c} points to {b}.", b
                    links += f" A separate entry points to {c}."
                evidence = f"{links} {target} ends the chain and has code {value}."
                query = f"Follow the chain from {a}. What code is at its end?"
            elif task == "multi":
                evidence = f"First switch: {other}. Second switch: {other ^ value}."
                query = "Are the two switches different? Return 1 for yes or 0 for no."
            elif task == "long":
                evidence += " " + distractors
            prompt = f"\nQuestion: {query}\nAnswer with one digit (0 or 1).\nAnswer:"
            result.append(Example(template.format(evidence), prompt, value))
    return result


def device_sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def transmitted(value, dtype):
    restored = decode_value(channel_value(value, dtype))
    return restored + (value - value.detach())


def export_adapters(directory, weights, models, config):
    """Export model-facing files with no dataset metadata or predictions."""
    from safetensors.torch import save_file

    channel = {key: config[key] for key in ("kind", "slots", "width", "dtype", "layer")}
    identity = hashlib.sha256(
        json.dumps({"models": models, "channel": channel}, sort_keys=True).encode()
    )
    for role, name in (("sender", "compressor"), ("receiver", "decoder")):
        folder = directory / role
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / "adapter.safetensors"
        prefix = f"{name}."
        save_file(
            {
                key.removeprefix(prefix): value.cpu()
                for key, value in weights.items()
                if key.startswith(prefix)
            },
            checkpoint,
        )
        identity.update(checkpoint.read_bytes())
    for role, model in models.items():
        write_json(
            directory / role / "adapter.json",
            {
                "space": identity.hexdigest(),
                "model": model,
                "channel": channel,
            },
        )
    return identity.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", choices=MODELS, default="qwen")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument(
        "--kind",
        choices=("linear", "mlp", "mean", "attention", "random"),
        default="linear",
    )
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "int8"), default="float32"
    )
    parser.add_argument("--task", choices=TASKS, default="retrieval")
    parser.add_argument("--slots", type=int, choices=(1, 2, 4, 8, 16), default=4)
    parser.add_argument("--width", type=int, choices=(64, 128, 256, 512), default=64)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--eval", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--text-baseline", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/genesis-007"))
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch < 1
        or any(n < 2 or n % 2 for n in (args.train, args.eval))
    ):
        parser.error(
            "epochs and batch must be positive and split sizes must be positive and even"
        )
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    sender = FrozenLM(*MODELS["qwen"], args.device)
    receiver = FrozenLM(*MODELS[args.receiver], args.device)
    ids = receiver.answer_ids(ANSWERS)
    sender_parameters = sum(p.numel() for p in sender.model.base_model.parameters())
    receiver_parameters = sum(p.numel() for p in receiver.model.base_model.parameters())
    compressor = Compressor(sender.hidden_size, args.slots, args.width, args.kind).to(
        args.device
    )
    decoder = nn.Linear(args.width, receiver.hidden_size).to(args.device)
    # Start near the scale of native token embeddings.
    with torch.no_grad():
        decoder.weight.mul_(0.02)
        decoder.bias.zero_()
    parameters = [*compressor.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=0.003)
    splits = [
        paired_examples(split, args.task, size, args.seed + 100 + split)
        for split, size in enumerate((args.train, args.eval, args.eval))
    ]

    def encode_split(examples):
        batches = []
        for start in range(0, len(examples), args.batch):
            contexts = [
                example.context for example in examples[start : start + args.batch]
            ]
            batches.append(sender.hidden(contexts, args.layer))
        length = max(hidden.shape[1] for hidden, _ in batches)
        hidden = torch.cat(
            [nn.functional.pad(h, (0, 0, 0, length - h.size(1))) for h, _ in batches]
        )
        mask = torch.cat(
            [nn.functional.pad(m, (0, length - m.size(1))) for _, m in batches]
        )
        return hidden, mask

    @torch.no_grad()
    def evaluate(examples, hidden, mask, mode):
        device_sync(args.device)
        started = perf_counter()
        latent = None
        if mode in {"latent", "paired_swap", "shuffled", "random"}:
            latent = transmitted(compressor(hidden, mask), args.dtype)
        if mode == "paired_swap":
            latent = latent[torch.arange(len(latent), device=latent.device) ^ 1]
        elif mode == "shuffled":
            order = torch.randperm(len(latent), device=latent.device)
            while (order == torch.arange(len(latent), device=latent.device)).any():
                order = torch.randperm(len(latent), device=latent.device)
            latent = latent[order]
        elif mode == "random":
            latent = torch.randn_like(latent) * latent.square().mean().sqrt()
        correct = []
        predictions = []
        decoder_seconds = 0.0
        baseline_token_work = 0
        latent_token_work = 0
        for start in range(0, len(examples), args.batch):
            batch = examples[start : start + args.batch]
            queries = [item.query for item in batch]
            prefix = None
            if mode == "token_budget_single_model":
                sender_tokens = int(mask[start : start + len(batch)].sum(1).max())
                query_tokens = receiver.tokenize(queries).input_ids.size(1)
                latent_work = (
                    sender_tokens * sender_parameters
                    + (query_tokens + args.slots) * receiver_parameters
                )
                queries = [item.context + item.query for item in batch]
                context_tokens = receiver.tokenize(queries).input_ids.size(1)
                extra = max(0, ceil(latent_work / receiver_parameters) - context_tokens)
                if extra:
                    prefix = torch.zeros(
                        len(batch), extra, receiver.hidden_size, device=args.device
                    )
                baseline_token_work += (
                    len(batch) * (context_tokens + extra) * receiver_parameters
                )
                latent_token_work += len(batch) * latent_work
            elif mode == "full_context":
                queries = [item.context + item.query for item in batch]
            elif mode == "text":
                queries = [
                    text_messages[start + i] + item.query
                    for i, item in enumerate(batch)
                ]
            elif mode != "no_message":
                device_sync(args.device)
                decoder_started = perf_counter()
                prefix = decoder(latent[start : start + len(batch)])
                device_sync(args.device)
                decoder_seconds += perf_counter() - decoder_started
            answers = receiver.answer_logits(queries, ids, prefix).argmax(1).tolist()
            predictions.extend(answers)
            correct.extend(
                int(answer == item.answer) for answer, item in zip(answers, batch)
            )
        device_sync(args.device)
        result = {
            "accuracy": sum(correct) / len(correct),
            "correct": sum(correct),
            "count": len(correct),
            "receiver_path_ms_per_example": 1000
            * (perf_counter() - started)
            / len(correct),
            "predictions": predictions,
            "decoder_ms_per_example": 1000 * decoder_seconds / len(examples),
        }
        if latent_token_work:
            result["parameter_token_budget_ratio"] = (
                baseline_token_work / latent_token_work
            )
        return result

    with patch.object(
        sender.model, "generate", side_effect=AssertionError("sender generated text")
    ) as audit:
        train_h, train_mask = encode_split(splits[0])
        val_h, val_mask = encode_split(splits[1])
        history, best, best_score = [], None, -1
        for epoch in range(args.epochs):
            losses = []
            for indices in torch.randperm(args.train).split(args.batch):
                batch = [splits[0][index] for index in indices.tolist()]
                latent = transmitted(
                    compressor(train_h[indices], train_mask[indices]), args.dtype
                )
                logits = receiver.answer_logits(
                    [item.query for item in batch], ids, decoder(latent)
                )
                labels = torch.tensor(
                    [item.answer for item in batch], device=args.device
                )
                loss = nn.functional.cross_entropy(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                if not history and not losses:
                    gradient_norms = [float(p.grad.norm()) for p in parameters]
                    if not all(torch.isfinite(torch.tensor(gradient_norms))) or not any(
                        gradient_norms
                    ):
                        raise RuntimeError("no finite nonzero adapter gradient")
                optimizer.step()
                losses.append(float(loss.detach()))
            validation = evaluate(splits[1], val_h, val_mask, "latent")["accuracy"]
            history.append(
                {"loss": sum(losses) / len(losses), "validation_accuracy": validation}
            )
            print(epoch + 1, history[-1], flush=True)
            if validation > best_score:
                best_score = validation
                best = {
                    key: value.detach().clone()
                    for key, value in nn.ModuleDict(
                        {"compressor": compressor, "decoder": decoder}
                    )
                    .state_dict()
                    .items()
                }
        adapters = nn.ModuleDict({"compressor": compressor, "decoder": decoder})
        adapters.load_state_dict(best)
        device_sync(args.device)
        started = perf_counter()
        test_h, test_mask = encode_split(splits[2])
        device_sync(args.device)
        sender_ms = 1000 * (perf_counter() - started) / args.eval
        metrics = {
            mode: evaluate(splits[2], test_h, test_mask, mode)
            for mode in (
                "latent",
                "paired_swap",
                "shuffled",
                "random",
                "no_message",
                "full_context",
                "token_budget_single_model",
            )
        }
        with torch.no_grad():
            device_sync(args.device)
            started = perf_counter()
            test_payload = channel_value(compressor(test_h, test_mask), args.dtype)
            device_sync(args.device)
            encoder_ms = 1000 * (perf_counter() - started) / args.eval
    if args.text_baseline:
        started = perf_counter()
        text_messages = [
            sender.generate_text([item.context + item.query], max_new_tokens=4)
            for item in splits[2]
        ]
        metrics["text"] = evaluate(splits[2], test_h, test_mask, "text")
        metrics["text"].update(
            total_ms_per_example=1000 * (perf_counter() - started) / args.eval,
            mean_payload_bits=8
            * sum(len(text.encode()) for text in text_messages)
            / args.eval,
            messages=text_messages,
        )
    predictions = metrics["latent"]["predictions"]
    swapped = metrics["paired_swap"]["predictions"]
    import safetensors
    import transformers

    config = vars(args).copy()
    config.pop("out")
    models = {"sender": MODELS["qwen"], "receiver": MODELS[args.receiver]}
    space = export_adapters(args.out / "runtime", best, models, config)
    wire = from_tensor(
        test_payload[0], space=space, encoder=args.kind, adapter="prefix-v1"
    )
    result = {
        "config": config,
        "models": models,
        "environment": {
            **environment(),
            "transformers": transformers.__version__,
            "safetensors": safetensors.__version__,
        },
        "data_seeds": [args.seed + 100 + split for split in range(3)],
        "history": history,
        "first_batch_adapter_gradient_norms": gradient_norms,
        "adapter_parameters": sum(p.numel() for p in parameters),
        "frozen_parameters": {
            name: sum(p.numel() for p in agent.model.parameters())
            for name, agent in (("sender", sender), ("receiver", receiver))
        },
        "sender_generate_calls_on_latent_path": audit.call_count,
        "sender_hidden_ms_per_example": sender_ms,
        "compressor_ms_per_example": encoder_ms,
        "latent_path_ms_per_example": sender_ms
        + metrics["latent"]["receiver_path_ms_per_example"],
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "payload_bits": len(wire.payload) * 8,
        "frame_bits": len(encode(wire)) * 8,
        "paired_intervention_flip_rate": sum(
            a != b for a, b in zip(predictions, swapped)
        )
        / args.eval,
        "metrics": metrics,
    }
    write_json(args.out / "metrics.json", result)
    print(json.dumps({mode: row["accuracy"] for mode, row in metrics.items()}))


if __name__ == "__main__":
    main()
