"""Matched packet replication of Genesis-008D."""

import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch

from lcp.genesis007 import ANSWERS, MODELS, Compressor, FrozenLM, paired_examples
from lcp.genesis009 import OUT

KINDS = (
    "vector",
    "tensor",
    "svdfix",
    "tucker",
    "dynamic",
    "channel",
    "static",
    "learned",
    "svdfix_dynamic",
    "tucker_dynamic",
)


def factor(x, kind):
    if kind == "svdfix":
        u, s, v = torch.linalg.svd(x.reshape(-1, 4, 4))
        w = s[:, :2, None].sqrt()
        return torch.cat([u.mT[:, :2] * w, v[:, :2] * w], 1)
    if kind == "tucker":
        t = x.reshape(4, 8, 8)
        a, b, c = [
            torch.linalg.svd(t.movedim(i, 0).flatten(1), full_matrices=False)[0][:, :r]
            for i, r in enumerate((4, 6, 6))
        ]
        core = torch.einsum("ijk,ia,jb,kc->abc", t, a, b, c)
        return torch.cat([v.flatten() for v in (a, b, c, core)])
    return x.flatten() if kind == "vector" else x.reshape(16, 4, 4)


def restore(v, kind):
    if kind == "svdfix":
        m = v.reshape(-1, 4, 4)
        v = m[:, :2].mT @ m[:, 2:]
    if kind == "tucker":
        a, b, c, t = v.split([16, 48, 48, 144])
        v = torch.einsum(
            "abc,ia,jb,kc->ijk",
            t.view(4, 6, 6),
            a.view(4, 4),
            b.view(8, 6),
            c.view(8, 6),
        )
    return v.reshape(2, 128)


def calibrate(z, kind, bits):
    if bits >= 16 or kind not in ("channel", "static", "learned"):
        return b""
    s = z.abs().amax(0) if kind == "channel" else z.abs().max().reshape(1)
    if kind == "learned":
        q = 2 ** (bits - 1) - 1
        candidates = s * torch.linspace(0.2, 1, 81)[:, None, None, None]
        error = (
            (((z / candidates).clamp(-1, 1) * q).round() * candidates / q - z)
            .square()
            .flatten(1)
            .mean(1)
        )
        s = candidates[error.argmin()]
    return s.clamp_min(1e-5).half().numpy().tobytes()


def packet(x, kind, bits, setup):
    base = kind.removesuffix("_dynamic")
    v = factor(x, base).flatten()
    meta = (
        v.abs().max().reshape(1).clamp_min(1e-5).half().numpy().tobytes()
        if kind.endswith("dynamic")
        else bytes(2)
    )

    def scale(header):
        data = setup or (header if kind.endswith("dynamic") else b"")
        return (
            torch.frombuffer(bytearray(data), dtype=torch.float16).float()
            if data
            else 1.0
        )

    if bits >= 16:
        w = v.half() if bits == 16 else v
    else:
        q = 2 ** (bits - 1) - 1
        w = ((v / scale(meta)).clamp(-1, 1) * q).round().to(torch.int8)
        if bits == 4:
            w = (w[::2] + 7) * 16 + (w[1::2] + 7)
    frame = meta + w.numpy().tobytes()
    y = torch.frombuffer(bytearray(frame[2:]), dtype=w.dtype)
    if bits == 4:
        y = torch.stack([(y >> 4) & 15, y & 15], 1).flatten() - 7
    out = y.float()
    if bits < 16:
        out = out * scale(frame[:2]) / q
    return restore(out, base), len(frame)


@torch.no_grad()
def main():
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    sender, receiver = [FrozenLM(*MODELS[k], "cpu") for k in ("qwen", "smollm")]
    ids = receiver.answer_ids(ANSWERS)
    comp = Compressor(sender.hidden_size, 2, 128, "attention")
    dec = torch.nn.Linear(128, receiver.hidden_size)
    rows = []
    with patch.object(sender.model, "generate", side_effect=AssertionError):
        for seed in range(901, 906):
            path = Path(f"outputs/fit009-{seed}")
            for role, module in (("sender", comp), ("receiver", dec)):
                module.load_state_dict(
                    load_file(path / "runtime" / role / "adapter.safetensors")
                )
            (OUT / f"fit-{seed}.json").write_bytes((path / "metrics.json").read_bytes())

            def examples(split, key):
                ex = paired_examples(split, "retrieval", 8, key)
                return comp(
                    *sender.hidden(
                        [f"File {key}-{i // 2}. {e.context}" for i, e in enumerate(ex)],
                        -1,
                    )
                )

            train = examples(0, 7000 + seed)
            z = torch.cat([examples(2, j) for j in range(811, 816)])
            queries = [paired_examples(2, "retrieval", 2, 811)[0].query] * 8
            order = torch.randperm(
                len(z), generator=torch.Generator().manual_seed(seed + 8000)
            )
            for bits in (32, 16, 8, 4):
                for kind in KINDS if bits < 16 else KINDS[:4]:
                    setup = calibrate(train, kind, bits)
                    start = perf_counter_ns()
                    batch = [packet(x, kind, bits, setup) for x in z]
                    elapsed = perf_counter_ns() - start
                    y = torch.stack([r[0] for r in batch])
                    start = perf_counter_ns()
                    pred = torch.cat(
                        [
                            receiver.answer_logits(queries, ids, dec(v)).argmax(1)
                            for v in y.split(8)
                        ]
                    )
                    labels = torch.arange(len(z)) % 2
                    rows.append(
                        {
                            "seed": seed,
                            "kind": kind,
                            "bits": bits,
                            "bytes": batch[0][1],
                            "setup": len(setup),
                            "codec_ns": elapsed,
                            "receiver_ns": perf_counter_ns() - start,
                            "mse": (y - z).square().flatten(1).mean(1).tolist(),
                            "prediction": pred.tolist(),
                            "accuracy": [
                                (pred[ix] == labels).float().mean().item()
                                for ix in (
                                    torch.arange(len(z)),
                                    order,
                                    torch.arange(len(z)) ^ 1,
                                )
                            ],
                        }
                    )
            (OUT / "quant.json").write_text(json.dumps(rows))
            print(seed, flush=True)


if __name__ == "__main__":
    main()
