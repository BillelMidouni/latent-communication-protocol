"""Small Transformer with explicit attention and residual intervention points."""

import torch
from torch import nn

from lcp.cortex.data import ENTITIES

DIMENSION = 48
LAYERS = 3
HEADS = 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_attention = nn.LayerNorm(DIMENSION)
        self.qkv = nn.Linear(DIMENSION, 3 * DIMENSION)
        self.output = nn.Linear(DIMENSION, DIMENSION)
        self.norm_mlp = nn.LayerNorm(DIMENSION)
        self.mlp = nn.Sequential(
            nn.Linear(DIMENSION, 2 * DIMENSION),
            nn.GELU(),
            nn.Linear(2 * DIMENSION, DIMENSION),
        )

    def forward(self, residual, ablate_head):
        batch, tokens, _ = residual.shape
        dim_head = DIMENSION // HEADS
        q, k, v = (
            self.qkv(self.norm_attention(residual))
            .reshape(batch, tokens, 3, HEADS, dim_head)
            .permute(2, 0, 3, 1, 4)
        )
        attention = ((q @ k.transpose(-2, -1)) / dim_head**0.5).softmax(-1)
        head_values = attention @ v
        if ablate_head is not None:
            head_values[:, ablate_head] = 0
        combined = head_values.transpose(1, 2).reshape(batch, tokens, DIMENSION)
        post_attention = residual + self.output(combined)
        out = post_attention + self.mlp(self.norm_mlp(post_attention))
        return out, attention, post_attention


class GraphTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Embedding(ENTITIES, DIMENSION)
        self.destination = nn.Embedding(ENTITIES, DIMENSION)
        self.token_kind = nn.Embedding(3, DIMENSION)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.readout = nn.Sequential(nn.LayerNorm(DIMENSION), nn.Linear(DIMENSION, 1))

    def forward(self, edges, query, task, *, record=False, patch=None, ablate=None):
        endpoints = torch.cat((query[:, None], edges), dim=1)
        kinds = torch.cat((task[:, None] + 1, torch.zeros_like(edges[..., 0])), dim=1)
        residual = (
            self.source(endpoints[..., 0])
            + self.destination(endpoints[..., 1])
            + self.token_kind(kinds)
        )
        states, attentions, post_attention_states = [], [], []
        for layer, block in enumerate(self.blocks):
            if patch is not None and patch[0] == layer:
                residual = torch.where(patch[2][..., None], patch[1], residual)
            if record:
                states.append(residual)
            head = ablate[1] if ablate is not None and ablate[0] == layer else None
            residual, attention, post_attention = block(residual, head)
            if record:
                attentions.append(attention)
                post_attention_states.append(post_attention)
        if patch is not None and patch[0] == LAYERS:
            residual = torch.where(patch[2][..., None], patch[1], residual)
        logits = self.readout(residual[:, 0]).squeeze(-1)
        if record:
            return logits, {
                "residual": [*states, residual],
                "attention": attentions,
                "post_attention": post_attention_states,
            }
        return logits
