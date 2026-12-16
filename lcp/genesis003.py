"""Genesis-003: held-out diagnostics of a jointly learned latent channel."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
from torch.nn import functional as F

from lcp.genesis import (
    NUM_ATTRIBUTES,
    NUM_VALUES,
    Receiver,
    Sender,
    encode_scenes,
    majority_baseline,
    make_scenes,
    split_scenes,
)

DIMS = (4, 8, 32)
SEEDS = (42, 43, 44, 45, 46)
REPEATS = 64


def partitions(seed):
    development, test = split_scenes(make_scenes(), seed=seed)
    train, validation = split_scenes(development, seed=seed + 1000)
    return train, validation, test


def scores(predictions, targets):
    correct = predictions == targets
    return {
        "attribute_accuracy": correct.float().mean().item(),
        "exact_scene_accuracy": correct.all(dim=-1).float().mean().item(),
    }


def predict(receiver, messages):
    shape = messages.shape[:-1]
    return (
        receiver(messages.reshape(-1, messages.shape[-1]))
        .argmax(-1)
        .reshape(*shape, NUM_ATTRIBUTES)
    )


def loss(receiver, messages, scenes):
    return F.cross_entropy(receiver(messages).reshape(-1, NUM_VALUES), scenes.flatten())


def fit_probe(train, val, train_scenes, validation_scenes):
    """Fit ridge readouts on train and select regularization on validation."""
    train, val = [F.pad(x.double(), (0, 1), value=1) for x in (train, val)]
    target = encode_scenes(train_scenes).double()
    penalty = torch.eye(train.shape[1], dtype=train.dtype)
    penalty[-1, -1] = 0

    candidates = []
    for alpha in (1e-4, 1e-2, 1.0, 100.0):
        weights = torch.linalg.solve(
            train.T @ train + alpha * penalty, train.T @ target
        )
        predictions = (val @ weights).reshape(-1, NUM_ATTRIBUTES, NUM_VALUES).argmax(-1)
        validation_score = scores(predictions, validation_scenes)["attribute_accuracy"]
        candidates.append((validation_score, alpha, weights))
    validation_score, alpha, weights = max(candidates, key=lambda row: row[0])

    def logits(messages):
        features = F.pad(messages.double(), (0, 1), value=1)
        return (features @ weights).reshape(-1, NUM_ATTRIBUTES, NUM_VALUES)

    return logits, {"alpha": alpha, "validation_attribute_accuracy": validation_score}


def probe(messages, scenes):
    train, val, test = messages
    logits, selection = fit_probe(train, val, scenes[0], scenes[1])
    return {**selection, **scores(predict(logits, test), scenes[2])}


def pca(messages):
    train, _, test = messages
    mean = train.mean(0)
    _, singular, axes = torch.linalg.svd(train - mean, full_matrices=False)
    variance = singular.square()
    return (
        (test - mean) @ axes[:2].T,
        (variance[:2] / variance.sum().clamp_min(1e-12)).tolist(),
    )


def distance_correlation(messages, scenes, rng):
    latent = torch.pdist(messages)
    hamming = torch.pdist(scenes.float(), p=0)
    a, b = latent - latent.mean(), hamming - hamming.mean()
    if a.norm() == 0 or b.norm() == 0:
        return {"pearson": None, "permutation_p": None, "pairs": len(latent)}
    a, b = a / a.norm(), b / b.norm()
    observed = (a @ b).item()
    extremes = 0
    for _ in range(999):
        shuffled = scenes[torch.randperm(len(scenes), generator=rng)]
        distance = torch.pdist(shuffled.float(), p=0)
        centered = distance - distance.mean()
        extremes += abs((a @ (centered / centered.norm())).item()) >= abs(observed)
    return {
        "pearson": observed,
        "permutation_p": (extremes + 1) / 1000,
        "pairs": len(latent),
    }


def arithmetic(receiver, train_z, train, test_z, test, rng):
    sources, targets, offsets, attributes = [], [], [], []
    train_pairs = train[:, None] != train[None, :]
    test_pairs = test[:, None] != test[None, :]

    def matched(scenes, differences, attribute, old, new):
        return torch.where(
            differences[..., attribute]
            & (differences.sum(-1) == 1)
            & (scenes[:, None, attribute] == old)
            & (scenes[None, :, attribute] == new)
        )

    for attribute in range(NUM_ATTRIBUTES):
        # Match the other attributes; estimate each directed edit on training pairs.
        for old in range(NUM_VALUES):
            for new in range(NUM_VALUES):
                if old == new:
                    continue
                left, right = matched(train, train_pairs, attribute, old, new)
                if len(left) == 0:
                    continue
                start, end = matched(test, test_pairs, attribute, old, new)
                sources.extend(test_z[start])
                targets.extend(test[end])
                offsets.extend(
                    (train_z[right] - train_z[left]).mean(0).expand(len(start), -1)
                )
                attributes.extend([attribute] * len(start))

    if not sources:
        return {"eligible_edits": 0}
    source, target, offset = map(torch.stack, (sources, targets, offsets))
    direction = torch.randn(REPEATS, *offset.shape, generator=rng)
    random_offset = F.normalize(direction, dim=-1) * offset.norm(dim=-1, keepdim=True)
    mask = F.one_hot(torch.tensor(attributes), NUM_ATTRIBUTES).bool()

    def evaluate(messages):
        correct = predict(receiver, messages) == target
        return {
            "edited_attribute_accuracy": correct[..., mask].float().mean().item(),
            "unchanged_attribute_accuracy": correct[..., ~mask].float().mean().item(),
            "exact_scene_accuracy": correct.all(-1).float().mean().item(),
        }

    return {
        "eligible_edits": len(source),
        "learned": evaluate(source + offset),
        "same_norm_random": evaluate(source + random_offset),
        "no_edit": evaluate(source),
    }


def quantize(messages, bits):
    """Uniform fixed-length scalar quantization of the sender's tanh range."""
    levels = (1 << bits) - 1
    symbols = ((messages.clamp(-1, 1) + 1) * (levels / 2)).round().long()
    return symbols, symbols.to(messages.dtype) * (2 / levels) - 1


def write_pca(path, points):
    """Plot held-out projections, with one panel per ground-truth attribute."""
    xy = torch.tensor([row["pc"] for row in points])
    span = (xy.amax(0) - xy.amin(0)).clamp_min(1e-9)
    display = (xy - xy.amin(0)) / span
    colors = ("#0072b2", "#d55e00", "#009e73", "#a24a89")
    width, height = 750, 270
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"',
        f' viewBox="0 0 {width} {height}" role="img">',
        "<title>Held-out scenes projected onto train-fitted principal components</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#222">',
    ]
    for attribute in range(NUM_ATTRIBUTES):
        x0 = 30 + 245 * attribute
        svg += [
            f'<text x="{x0}" y="22">Attribute {attribute + 1}</text>',
            f'<rect x="{x0}" y="35" width="205" height="180" fill="none" stroke="#aaa"/>',
            f'<text x="{x0}" y="232">PC2 ↑ / PC1 →</text>',
        ]
        for row, (x, y) in zip(points, display.tolist()):
            color = colors[row["scene"][attribute]]
            svg.append(
                f'<circle cx="{x0 + 8 + x * 189:.2f}" cy="{207 - y * 164:.2f}" '
                f'r="4" fill="{color}"><title>{row["scene"]}</title></circle>'
            )
    for value, color in enumerate(colors):
        x = 30 + value * 75
        svg.append(f'<circle cx="{x}" cy="253" r="4" fill="{color}"/>')
        svg.append(f'<text x="{x + 9}" y="257">Value {value}</text>')
    path.write_text("\n".join([*svg, "</g></svg>"]), encoding="utf-8")


def run(dim, seed, epochs, output):
    torch.manual_seed(seed)
    scenes = partitions(seed)
    train, val, test = scenes
    sender, receiver = Sender(dim), Receiver(dim)
    with torch.no_grad():
        random_messages = [sender(split) for split in scenes]
        untrained = scores(predict(receiver, random_messages[-1]), test)
    optimizer = torch.optim.Adam(
        [*sender.parameters(), *receiver.parameters()], lr=0.005
    )
    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss(receiver, sender(train), train).backward()
        optimizer.step()
        with torch.no_grad():
            validation_loss = loss(receiver, sender(val), val).item()
        history.append(validation_loss)
        if validation_loss < best_loss:
            best_loss = validation_loss
            checkpoint = {
                "message_dim": dim,
                "hidden_dim": 64,
                "seed": seed,
                "epoch": epoch,
                "sender": {
                    key: value.clone() for key, value in sender.state_dict().items()
                },
                "receiver": {
                    key: value.clone() for key, value in receiver.state_dict().items()
                },
                "splits": dict(zip(("train", "validation", "test"), scenes)),
            }
    output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output / "checkpoint.pt")
    sender.load_state_dict(checkpoint["sender"])
    receiver.load_state_dict(checkpoint["receiver"])
    return analyze(
        dim,
        seed,
        history,
        checkpoint,
        sender,
        receiver,
        scenes,
        random_messages,
        untrained,
        output,
    )


@torch.no_grad()
def analyze(
    dim,
    seed,
    history,
    checkpoint,
    sender,
    receiver,
    scenes,
    random_messages,
    untrained,
    output,
):
    train, _, test = scenes
    messages = [sender(split) for split in scenes]
    train_z, _, test_z = messages
    points, explained = pca(messages)
    coordinates = [
        {"scene": scene, "pc": point}
        for scene, point in zip(test.tolist(), points.tolist())
    ]
    baseline = scores(predict(receiver, test_z), test)
    mean = train_z.mean(0)
    # Replace coordinates with their training means, separately and cumulatively.
    single = []
    for coordinate in range(dim):
        ablated = test_z.clone()
        ablated[:, coordinate] = mean[coordinate]
        single.append(scores(predict(receiver, ablated), test))
    order = train_z.var(0).argsort(descending=True, stable=True)
    cumulative = {}
    for count in (dim // 4, dim // 2, dim):
        ablated = test_z.clone()
        ablated[:, order[:count]] = mean[order[:count]]
        cumulative[str(count)] = scores(predict(receiver, ablated), test)

    direction = torch.randn(
        REPEATS, *test_z.shape, generator=torch.Generator().manual_seed(seed + 3000)
    )
    scale = (train_z - mean).square().mean().sqrt()
    noise = {
        str(level): scores(predict(receiver, test_z + level * scale * direction), test)
        for level in (0, 0.25, 0.5, 1, 2)
    }
    quantization = []
    for bits in (1, 2, 3, 4, 8):
        symbols, reconstructed = quantize(test_z, bits)
        quantization.append(
            {
                "bits_per_coordinate": bits,
                "bits_per_scene": bits * dim,
                "distinct_test_codes": len(symbols.unique(dim=0)),
                **scores(predict(receiver, reconstructed), test),
            }
        )
    result = {
        "experiment": "Genesis-003",
        "dimension": dim,
        "seed": seed,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "epochs": len(history),
        "selected_epoch": checkpoint["epoch"],
        "validation_loss_by_epoch": history,
        "splits": {key: value.tolist() for key, value in checkpoint["splits"].items()},
        "trained": baseline,
        "untrained": untrained,
        "majority": majority_baseline(train, test),
        "probe": probe(messages, scenes),
        "random_sender_probe": probe(random_messages, scenes),
        "pca": {
            "train_explained_variance_ratio": explained,
            "test_points": coordinates,
        },
        "arithmetic": arithmetic(
            receiver,
            train_z,
            train,
            test_z,
            test,
            torch.Generator().manual_seed(seed + 2000),
        ),
        "distance": distance_correlation(
            test_z, test, torch.Generator().manual_seed(seed + 4000)
        ),
        "ablation": {
            "single_coordinate": single,
            "highest_train_variance_first": cumulative,
        },
        "noise": {
            "train_centered_rms": scale.item(),
            "repeats": REPEATS,
            "scores": noise,
        },
        "quantization": quantization,
    }
    write_pca(output / "pca.svg", coordinates)
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", nargs="+", type=int, choices=DIMS, default=DIMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("outputs/genesis-003"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for dim in args.dimensions:
        for seed in args.seeds:
            result = run(dim, seed, args.epochs, args.output / f"dim_{dim}_seed_{seed}")
            print(
                json.dumps(
                    {
                        key: result[key]
                        for key in ("dimension", "seed", "selected_epoch", "trained")
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
