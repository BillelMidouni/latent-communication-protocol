"""Readouts, attention statistics, and interventions for Cortex."""

import torch
from torch.nn import functional as F

from lcp.cortex.data import ENTITIES, shortest_path
from lcp.cortex.model import HEADS, LAYERS
from lcp.repro import generator


def model_inputs(batch):
    return (
        batch.edges.flatten(0, 1),
        batch.query.repeat_interleave(2, 0),
        batch.task.repeat_interleave(2),
    )


def accuracy(logits, labels):
    return ((logits > 0) == labels.bool()).float().mean().item()


def performance(logits, batch):
    logits = logits.reshape_as(batch.labels)
    by_task_hops = {}
    for task in batch.task.unique().tolist():
        for hops in batch.hops.unique().tolist():
            mask = (batch.task == task) & (batch.hops == hops)
            if mask.any():
                by_task_hops[f"task_{task}_hops_{hops}"] = {
                    "examples": 2 * int(mask.sum()),
                    "correct": int(((logits[mask] > 0) == batch.labels[mask]).sum()),
                }
    return {
        "accuracy": accuracy(logits, batch.labels),
        "both_counterfactuals_correct": (
            ((logits > 0) == batch.labels).all(-1).float().mean().item()
        ),
        "positive_minus_negative_logit": (logits[:, 0] - logits[:, 1]).mean().item(),
        "by_task_hops": by_task_hops,
    }


def baselines(batch):
    labels = batch.labels
    direct = torch.zeros_like(labels)
    bfs = torch.zeros_like(labels)
    for family, (graphs, query, hops) in enumerate(
        zip(batch.edges.tolist(), batch.query.tolist(), batch.hops.tolist())
    ):
        for version, graph in enumerate(graphs):
            distance = shortest_path(graph, *query)
            bfs[family, version] = distance is not None
            direct[family, version] = tuple(query) in map(tuple, graph)
            if (version == 0 and distance != hops) or (
                version == 1 and distance is not None
            ):
                raise ValueError("Dataset label disagrees with BFS")
    return {
        "constant_negative": performance(
            torch.zeros_like(labels, dtype=torch.float), batch
        ),
        "direct_edge": performance(direct.float(), batch),
        "breadth_first_search": performance(bfs.float(), batch),
    }


def bag_features(batch):
    """Uses query identities and entity marginals, omitting edge connectivity."""
    edges, query, task = model_inputs(batch)
    counts = F.one_hot(edges, ENTITIES).sum(1).flatten(1)
    return torch.cat(
        (
            counts / edges.shape[1],
            F.one_hot(query, ENTITIES).flatten(1),
            F.one_hot(task, 2),
        ),
        dim=-1,
    ).double()


def ridge_fit(train, validation, targets, validation_targets, classes):
    x = F.pad(train.double(), (0, 1), value=1)
    v = F.pad(validation.double(), (0, 1), value=1)
    y = F.one_hot(targets, classes).double()
    penalty = torch.eye(x.shape[-1], dtype=x.dtype)
    penalty[-1, -1] = 0
    values = []
    for regularization in (0.01, 1.0, 100.0):
        weights = torch.linalg.solve(x.T @ x + regularization * penalty, x.T @ y)
        score = ((v @ weights).argmax(-1) == validation_targets).float().mean().item()
        values.append((score, regularization, weights))
    validation_accuracy, regularization, weights = max(values, key=lambda row: row[0])
    return weights, {
        "validation_accuracy": validation_accuracy,
        "regularization": regularization,
    }


def bag_baseline(train, validation, evaluations):
    weights, info = ridge_fit(
        bag_features(train),
        bag_features(validation),
        train.labels.flatten(),
        validation.labels.flatten(),
        2,
    )
    result = {}
    for name, batch in evaluations.items():
        logits = F.pad(bag_features(batch), (0, 1), value=1) @ weights
        result[name] = performance(logits[:, 1] - logits[:, 0], batch)
    return {"selection": info, "evaluation": result}


@torch.no_grad()
def traces(model, batch):
    query_states = [[] for _ in range(LAYERS + 1)]
    for indices in torch.arange(len(batch)).split(128):
        inputs = model_inputs(batch.subset(indices))
        _, activations = model(*inputs, record=True)
        for layer, residual in enumerate(activations["residual"]):
            query_states[layer].append(residual[:, 0])
    return [torch.cat(parts) for parts in query_states]


def probes(train, validation, test_sets):
    states, batch = train
    val_states, val_batch = validation
    targets = {"label": (batch.labels.flatten(), val_batch.labels.flatten(), 2)}
    for hop in range(4):
        targets[f"hop_{hop + 1}_entity"] = (
            batch.trace[:, :, hop].flatten(),
            val_batch.trace[:, :, hop].flatten(),
            ENTITIES,
        )
    result = {}
    for name, (y, val_y, classes) in targets.items():
        result[name] = []
        for layer, (x, v) in enumerate(zip(states, val_states)):
            weights, selection = ridge_fit(
                x[y >= 0], v[val_y >= 0], y[y >= 0], val_y[val_y >= 0], classes
            )
            evaluation = {}
            for split, (test_states, test) in test_sets.items():
                target = (
                    test.labels.flatten()
                    if name == "label"
                    else test.trace[:, :, int(name.split("_")[1]) - 1].flatten()
                )
                x_test = test_states[layer][target >= 0]
                prediction = (F.pad(x_test.double(), (0, 1), value=1) @ weights).argmax(
                    -1
                )
                evaluation[split] = {
                    "correct": int((prediction == target[target >= 0]).sum()),
                    "examples": len(prediction),
                }
            result[name].append({"layer": layer, **selection, "evaluation": evaluation})
    return result


@torch.no_grad()
def head_selection(model, validation):
    inputs = model_inputs(validation)
    selected = []
    for layer in range(LAYERS):
        losses = [
            F.binary_cross_entropy_with_logits(
                model(*inputs, ablate=(layer, head)),
                validation.labels.flatten().float(),
            ).item()
            for head in range(HEADS)
        ]
        selected.append(
            {
                "head": max(range(HEADS), key=losses.__getitem__),
                "validation_losses": losses,
            }
        )
    return selected


@torch.no_grad()
def interventions(model, batch, selected, seed):
    inputs = model_inputs(batch)
    clean_labels = torch.ones(len(batch))
    corrupt_labels = torch.zeros(len(batch))
    logits, activations = model(*inputs, record=True)
    paired = logits.reshape(-1, 2)
    # Uniformly sample two unchanged edge positions per family, without replacement.
    rng = generator(seed)
    random_order = torch.rand(batch.changed.shape, generator=rng).masked_fill(
        batch.changed, -1
    )
    random_edges = torch.zeros_like(batch.changed).scatter_(
        1, random_order.topk(2).indices, True
    )
    empty_query = torch.zeros((len(batch), 1), dtype=torch.bool)
    query_only = F.pad(torch.zeros_like(batch.changed), (1, 0), value=True)
    masks = {
        "query": query_only,
        "changed_edges": torch.cat((empty_query, batch.changed), 1),
        "random_edges": torch.cat((empty_query, random_edges), 1),
    }
    positive = (batch.edges[:, 0], batch.query, batch.task)
    negative = (batch.edges[:, 1], batch.query, batch.task)
    patching = []
    for layer, state in enumerate(activations["residual"]):
        layer_result = {}
        clean_state, corrupted_state = state[0::2], state[1::2]
        delta_norm = (clean_state - corrupted_state).norm(dim=-1, keepdim=True)
        directions = F.normalize(torch.randn(state[0::2].shape, generator=rng), dim=-1)
        random_delta = directions * delta_norm
        conditions = [
            (name, mask, clean_state, corrupted_state) for name, mask in masks.items()
        ]
        conditions.append(
            (
                "same_norm_random",
                masks["changed_edges"],
                corrupted_state + random_delta,
                clean_state - random_delta,
            )
        )
        for name, mask, restore_state, corrupt_state in conditions:
            restore = model(*negative, patch=(layer, restore_state, mask))
            corrupt = model(*positive, patch=(layer, corrupt_state, mask))
            layer_result[name] = {
                "restore_positive_accuracy": accuracy(restore, clean_labels),
                "restore_logit_change": (restore - paired[:, 1]).mean().item(),
                "corrupt_negative_accuracy": accuracy(corrupt, corrupt_labels),
                "corrupt_logit_change": (corrupt - paired[:, 0]).mean().item(),
            }
        patching.append(layer_result)

    ablations, attention, geometry = [], [], []
    for layer in range(LAYERS):
        head_accuracies = [
            accuracy(model(*inputs, ablate=(layer, head)), batch.labels.flatten())
            for head in range(HEADS)
        ]
        head = selected[layer]["head"]
        ablations.append(
            {
                "head_accuracies": head_accuracies,
                "selected_head": head,
                "selected_accuracy": head_accuracies[head],
                "uniform_other_head_accuracy": sum(
                    value for i, value in enumerate(head_accuracies) if i != head
                )
                / (HEADS - 1),
            }
        )
        query_attention = activations["attention"][layer][:, :, 0, 1:]
        values = {}
        for name, mask in (("proof", batch.proof), ("foil", batch.foil)):
            repeated = mask.repeat_interleave(2, 0)
            values[name] = (
                (
                    (query_attention * repeated[:, None, :]).sum(-1)
                    / repeated.sum(-1, keepdim=True)
                )
                .mean(0)
                .tolist()
            )
        attention.append(values)

    for layer, state in enumerate(activations["residual"]):
        query = state[:, 0]
        geometry.append(
            {
                "query_residual_l2": query.norm(dim=-1).mean().item(),
                "paired_query_difference_l2": (query[0::2] - query[1::2])
                .norm(dim=-1)
                .mean()
                .item(),
                "query_attention_update_l2": None
                if layer == LAYERS
                else (activations["post_attention"][layer][:, 0] - query)
                .norm(dim=-1)
                .mean()
                .item(),
            }
        )
    return {
        "clean": performance(logits, batch),
        "patching": patching,
        "ablations": ablations,
        "attention_per_edge": attention,
        "residual_geometry": geometry,
    }
