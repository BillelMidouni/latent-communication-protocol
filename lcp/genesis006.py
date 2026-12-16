"""Distributed observations, graph propagation, and interactive communication."""

import argparse
import random
from collections import deque
from itertools import product
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from lcp.repro import environment, initialize, write_json

CONTROLS = (
    "learned",
    "no_message",
    "single_agent",
    "random",
    "shuffled",
    "dropout",
    "symbolic",
    "fixed_projection",
    "oracle",
)
NODES = 40


def distributed_observations(agents, task):
    size, classes = (2, 2) if task == "parity" else (6, 3)
    values = torch.tensor(list(product(range(size), repeat=agents)))
    if task == "parity":
        labels = values.sum(1) % 2
    else:
        labels = torch.zeros(len(values), dtype=torch.long)
        for private in values.T:
            labels = ((1 - 2 * (private // 3)) * labels + private % 3) % 3
    # Compute the Bayes-optimal single-agent accuracy over the exact population.
    limits = []
    for column in values.T:
        count = torch.bincount(column * classes + labels, minlength=size * classes)
        limits.append(
            count.reshape(size, classes).max(1).values.sum().item() / len(labels)
        )
    return values, labels, size, classes, limits


def evaluate_accuracy(infer, labels):
    started = perf_counter()
    prediction = infer()
    latency = (perf_counter() - started) * 1e6 / len(labels)
    both_correct = None
    if prediction.ndim == 2:
        both_correct = (
            ((prediction[:, 0] == labels) & (prediction[:, 1] == 1 - labels))
            .float()
            .mean()
            .item()
        )
        prediction = prediction[:, 0]
    correct = (prediction == labels).sum().item()
    metrics = {
        "correct": correct,
        "count": len(labels),
        "accuracy": correct / len(labels),
        "batched_us_per_example": latency,
    }
    if both_correct is not None:
        metrics["both_terminal_relations_correct"] = both_correct
    return metrics


def observations(agents, task, epochs):
    values, labels, size, classes, limits = distributed_observations(agents, task)
    width = 8
    encoder = nn.Embedding(size, width)
    head = nn.Sequential(
        nn.Linear(width * agents, 64), nn.GELU(), nn.Linear(64, classes)
    )
    projection = torch.randn(size, width)
    fixed_head = nn.Sequential(
        nn.Linear(width * agents, 64), nn.GELU(), nn.Linear(64, classes)
    )
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *head.parameters(), *fixed_head.parameters()], lr=0.02
    )
    permutation = torch.randperm(len(labels))
    # Binary parity domains of size 4 or 8 are run as exhaustive truth-table tests.
    train, test = permutation, permutation
    if task != "parity":
        split = len(permutation) * 2 // 3
        train, test = permutation[:split], permutation[split:]
    for _ in range(epochs):
        for indices in train[torch.randperm(len(train))].split(128):
            inputs = values[indices]
            learned = head(encoder(inputs).flatten(1))
            fixed = fixed_head(projection[inputs].flatten(1))
            loss = nn.functional.cross_entropy(learned, labels[indices])
            loss += nn.functional.cross_entropy(fixed, labels[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    values, labels = values[test], labels[test]
    with torch.no_grad():
        messages = encoder(values)
        swapped = messages.roll(1, 0)
        random_messages = torch.randn_like(messages) * messages.square().mean().sqrt()
        dropout = messages.clone()
        dropout[:, -1] = 0
        local = torch.zeros_like(messages)
        local[:, 0] = messages[:, 0]
        symbolic = torch.zeros_like(labels)
        for private in values.T:
            if task == "parity":
                symbolic ^= private
            else:
                symbolic = ((1 - 2 * (private // 3)) * symbolic + private % 3) % 3
        outputs = {
            "symbolic": lambda: symbolic,
            "oracle": lambda: symbolic,
            "fixed_projection": lambda: fixed_head(
                projection[values].flatten(1)
            ).argmax(1),
        }
        for mode, payload in (
            ("learned", messages),
            ("shuffled", swapped),
            ("random", random_messages),
            ("dropout", dropout),
            ("single_agent", local),
            ("no_message", torch.zeros_like(messages)),
        ):
            outputs[mode] = lambda payload=payload: head(payload.flatten(1)).argmax(1)
        rows = {
            mode: evaluate_accuracy(infer, labels) for mode, infer in outputs.items()
        }
        for mode, row in rows.items():
            row["payload_bits"] = (
                (size - 1).bit_length() if mode == "symbolic" else width * 32
            )
            sends = agents if mode != "dropout" else agents - 1
            if mode in {"no_message", "single_agent", "oracle"}:
                row["payload_bits"], sends = 0, 0
            row["total_bits"] = sends * row["payload_bits"]
    return {
        "agents": agents,
        "task": task,
        "single_agent_population_ceiling": limits,
        "exhaustive_truth_table": task == "parity",
        "train_count": len(train),
        "parameter_count": sum(
            p.numel() for module in (encoder, head) for p in module.parameters()
        ),
        "fixed_projection_parameter_count": sum(
            p.numel() for p in fixed_head.parameters()
        ),
        "controls": rows,
    }


def bfs(edges, source, target):
    adjacency = {}
    for start, end in edges:
        adjacency.setdefault(start, []).append(end)
    seen, pending = {source}, deque([source])
    while pending:
        node = pending.popleft()
        if node == target:
            return 1
        for neighbor in adjacency.get(node, ()):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return 0


def graphs(count, agents, hops, family, seed):
    rng = random.Random(seed)
    adjacency = torch.zeros(count, agents, NODES, NODES)
    initial = torch.zeros(count, agents, NODES)
    labels, targets, signatures, oracle_inputs = [], [], set(), []
    for example in range(count):
        ids = rng.sample(range(NODES), NODES)
        owners = list(range(agents)) + rng.choices(range(agents), k=hops - agents)
        rng.shuffle(owners)
        source, target = ids[0], ids[2 * hops]
        switches = [rng.randrange(2) for _ in range(hops - 1)]
        switches.append((example % 2) ^ (sum(switches) % 2))
        edges = []
        for hop, flip in enumerate(switches):
            owner = owners[hop]
            for lane in (0, 1):
                edges.append(
                    (owner, ids[2 * hop + lane], ids[2 * (hop + 1) + (lane ^ flip)])
                )
        # Test families introduce branching diamonds and cycles off the query path.
        unused = ids[2 * (hops + 1) :]
        for offset in range(0, len(unused) - 3, 4):
            a, b, c, d = unused[offset : offset + 4]
            distractors = [(a, b), (b, d)]
            if family >= 1:
                distractors.extend(((a, c), (c, d)))
            if family >= 2:
                distractors.append((d, a))
            edges.extend(
                (rng.randrange(agents), start, end) for start, end in distractors
            )
        for owner, start, end in edges:
            adjacency[example, owner, start, end] = 1
        initial[example, owners[0], source] = 1
        centralized = [(start, end) for _, start, end in edges]
        alternate = ids[2 * hops + 1]
        oracle_inputs.append((centralized, source, target, alternate))
        label = bfs(centralized, source, target)
        assert label == 1 - example % 2
        labels.append(label)
        assert bfs(centralized, source, alternate) == 1 - label
        targets.append((target, alternate))
        signatures.add((source, target, tuple(sorted((a, b) for _, a, b in edges))))
    return (
        adjacency,
        initial,
        torch.tensor(targets),
        torch.tensor(labels),
        signatures,
        oracle_inputs,
    )


def ring_mask(agents, rng, held_out):
    while True:
        order = rng.sample(range(agents), agents)
        links = list(zip(order, order[1:] + order[:1]))
        contains_held_out = any({a, b} == {0, 1} for a, b in links)
        if contains_held_out == held_out:
            break
    wire = torch.eye(agents, dtype=torch.bool)
    for a, b in links:
        wire[a, b] = wire[b, a] = True
    return wire


class Propagation(nn.Module):
    def __init__(self, agents, heterogeneous):
        super().__init__()
        self.gates = nn.ModuleList(
            nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1))
            if index % 2
            else nn.Linear(1, 1)
            for index in range(agents if heterogeneous else 1)
        )
        self.threshold = nn.Parameter(torch.tensor(0.3))

    def forward(self, edges, initial, target, wires, mode, local_steps, projection):
        if mode == "dropout":
            edges = edges.clone()
            initial = initial.clone()
            edges[:, -1] = 0
            initial[:, -1] = 0
        state = initial
        gains = [
            gate(state.new_ones(1)).sigmoid().reshape(1, 1, 1) for gate in self.gates
        ]
        gains = torch.cat(gains, dim=1)
        if mode in {"symbolic", "fixed_projection"}:
            gains = 1
        for wire in wires:
            for _ in range(local_steps):
                propagated = (state.unsqueeze(-1) * edges).amax(2)
                state = torch.maximum(state, propagated * gains)
            if mode in {"no_message", "single_agent"}:
                continue
            messages = state
            if mode == "shuffled":
                messages = messages.roll(1, 0)
            elif mode == "random":
                messages = torch.rand_like(messages) * messages.square().mean().sqrt()
            elif mode == "dropout":
                messages = messages.clone()
                messages[:, -1] = 0
            elif mode == "fixed_projection":
                messages = ((messages @ projection) @ projection.T).clamp(0, 1)
            # Exclude self messages so interventions do not overwrite local state.
            remote = wire & ~torch.eye(wire.size(0), dtype=torch.bool)
            if mode == "dropout":
                remote[-1] = False
            incoming = (messages.unsqueeze(1) * remote[None, :, :, None]).amax(2)
            state = torch.maximum(state, incoming)
        for _ in range(local_steps):
            propagated = (state.unsqueeze(-1) * edges).amax(2)
            state = torch.maximum(state, propagated * gains)
        target_scores = state[:, 0].gather(1, target)
        # Only agent zero produces the final answer.
        threshold = (
            self.threshold if mode not in {"symbolic", "fixed_projection"} else 0.5
        )
        return (target_scores - threshold) * 20


def graph_experiment(interactive, heterogeneous, epochs, seed):
    agents = 5
    train = graphs(64, agents, 5, 0, seed + 1)
    unseen = graphs(64, agents, 5, 1, seed + 2)
    longer = graphs(64, agents, 8, 2, seed + 3)
    assert (
        not train[4] & unseen[4]
        and not train[4] & longer[4]
        and not unseen[4] & longer[4]
    )
    model = Propagation(agents, heterogeneous)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    projection = torch.linalg.qr(torch.randn(NODES, NODES // 2))[0]
    rng = random.Random(seed + 4)
    complete = torch.ones(agents, agents, dtype=torch.bool)
    local_steps = 1 if interactive else 2
    history = []

    for epoch in range(epochs):
        budget = (1, 2, 4, 8)[epoch % 4] if interactive else agents
        wires = [
            ring_mask(agents, rng, False) if interactive else complete
            for _ in range(budget)
        ]
        logits = model(*train[:3], wires, "learned", local_steps, projection)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits[:, 0], train[3].float()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))

    runs = []
    partners = ("seen", "held_out") if interactive else ("all_to_all",)
    with torch.no_grad():
        for split, data in (
            ("unseen_family", unseen),
            ("longer_cyclic_family", longer),
        ):
            for partner in partners:
                for budget in (1, 2, 4, 8) if interactive else (agents, 8):
                    wires = [
                        ring_mask(agents, rng, partner == "held_out")
                        if interactive
                        else complete
                        for _ in range(budget)
                    ]
                    sent = sum(int(wire.sum()) - agents for wire in wires)
                    rows = {}
                    for mode in CONTROLS:
                        infer = lambda mode=mode, data=data, wires=wires: (
                            torch.tensor(
                                [
                                    (
                                        bfs(edges, source, first),
                                        bfs(edges, source, second),
                                    )
                                    for edges, source, first, second in data[5]
                                ]
                            )
                            if mode == "oracle"
                            else (
                                model(*data[:3], wires, mode, local_steps, projection)
                                > 0
                            ).long()
                        )
                        row = evaluate_accuracy(infer, data[3])
                        payload_bits = NODES * (1 if mode == "symbolic" else 32)
                        if mode == "fixed_projection":
                            payload_bits = projection.size(1) * 32
                        traffic = sent
                        if mode in {"no_message", "single_agent", "oracle"}:
                            traffic, payload_bits = 0, 0
                        elif mode == "dropout":
                            traffic -= 2 * sum(
                                int(wire[-1].sum()) - 1 for wire in wires
                            )
                        row.update(
                            payload_bits=payload_bits, total_bits=traffic * payload_bits
                        )
                        rows[mode] = row
                    runs.append(
                        {
                            "split": split,
                            "partners": partner,
                            "rounds": budget,
                            "controls": rows,
                        }
                    )
    return {
        "agents": agents,
        "heterogeneous": heterogeneous,
        "history": history,
        "runs": runs,
        "data_seeds": [seed + 1, seed + 2, seed + 3],
        "partner_seed": seed + 4,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/genesis-006/metrics.json")
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    initialize(args.seed)
    write_json(
        args.out,
        {
            "environment": environment(),
            "seed": args.seed,
            "epochs": args.epochs,
            "A": [
                observations(n, task, args.epochs)
                for n in (2, 3, 5)
                for task in ("parity", "composition")
            ],
            "B": graph_experiment(False, False, args.epochs, args.seed + 20),
            "C": [
                graph_experiment(True, heterogeneous, args.epochs, args.seed + 30)
                for heterogeneous in (False, True)
            ],
        },
    )
    print(args.out)


if __name__ == "__main__":
    main()
