"""Balanced graph counterfactuals with randomized entity identifiers."""

from dataclasses import dataclass, fields
from itertools import pairwise

import torch

from lcp.repro import generator

ENTITIES = 32
EDGE_SLOTS = 24


@dataclass
class GraphBatch:
    edges: torch.Tensor  # [family, clean/corrupt, edge, endpoint]
    query: torch.Tensor  # [family, endpoint], shared by both counterfactuals
    task: torch.Tensor  # 0 = transitive closure, 1 = directed reachability
    hops: torch.Tensor
    trace: torch.Tensor  # [family, clean/corrupt, hop], -1 when absent
    proof: torch.Tensor  # [family, edge], source-chain edges in both graphs
    foil: torch.Tensor  # [family, edge], other chain
    changed: torch.Tensor  # [family, edge], two rewired terminal edges
    labels: torch.Tensor  # [family, clean/corrupt]

    def __len__(self):
        return len(self.task)

    def subset(self, index):
        return GraphBatch(*(getattr(self, field.name)[index] for field in fields(self)))


def shortest_path(edges, source, target):
    """Breadth-first search with explicit direction and a visited set."""
    adjacency = {}
    for start, end in edges:
        if start >= 0:
            adjacency.setdefault(start, []).append(end)
    queue = [(source, 0)]
    visited = {source}
    for node, depth in queue:
        if node == target:
            return depth
        for neighbor in adjacency.get(node, ()):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))
    return None


def make_graphs(seed, families, hop_range):
    """Each family has one reachable and one unreachable graph for exactly the same query."""
    rng = generator(seed)
    rows = []
    for family in range(families):
        hops = hop_range[(family // 2) % len(hop_range)]
        task = family % 2
        names = torch.randperm(ENTITIES, generator=rng).tolist()
        n = hops + 1
        left, right = names[:n], names[n : 2 * n]
        left_edges = list(pairwise(left))
        right_edges = list(pairwise(right))
        extra = names[2 * n :]
        if task == 0:
            # Disjoint DAG distractors instantiate the same transitive relation.
            distractors = list(pairwise(extra[:5])) + list(pairwise(extra[5:10]))
        else:
            # Back-edges and branches create cycles and dead ends without shortening the proof.
            distractors = [
                (left[1], left[0]),
                (right[1], right[0]),
                (left[1], extra[0]),
                (right[1], extra[1]),
                (extra[0], left[1]),
                (extra[1], right[1]),
                (extra[2], extra[3]),
                (extra[3], extra[2]),
            ]
        first = left_edges + right_edges + distractors
        second = first.copy()
        changed = (hops - 1, 2 * hops - 1)
        second[changed[0]] = (left[-2], right[-1])
        second[changed[1]] = (right[-2], left[-1])
        # Fill all remaining slots with non-query distractors, giving every hop
        # stratum the same token count. Preserve acyclicity in the transitive task.
        filler_nodes = extra if task == 0 else extra[4:]
        extra_edges = [
            (a, b)
            for i, a in enumerate(filler_nodes)
            for b in filler_nodes[i + 1 :]
            if (a, b) not in distractors
        ]
        extra_order = torch.randperm(len(extra_edges), generator=rng).tolist()
        added = [extra_edges[i] for i in extra_order[: EDGE_SLOTS - len(first)]]
        order = torch.randperm(EDGE_SLOTS, generator=rng).tolist()
        first += added
        second += added
        trace = left[1:] + [-1] * (6 - hops)
        negative_trace = trace.copy()
        negative_trace[hops - 1] = right[-1]
        rows.append(
            (
                [[graph[i] for i in order] for graph in (first, second)],
                (left[0], left[-1]),
                task,
                hops,
                (trace, negative_trace),
                [i < hops for i in order],
                [hops <= i < 2 * hops for i in order],
                [i in changed for i in order],
                (1, 0),
            )
        )
    return GraphBatch(*(torch.tensor(values) for values in zip(*rows)))


def verify_disjoint(batches):
    """Reject duplicate directed, entity-labeled graphs."""
    seen = set()
    for batch in batches:
        for edges in batch.edges.tolist():
            for graph in edges:
                signature = tuple(sorted(map(tuple, graph)))
                if signature in seen:
                    raise ValueError("Duplicate entity-labeled graph")
                seen.add(signature)
