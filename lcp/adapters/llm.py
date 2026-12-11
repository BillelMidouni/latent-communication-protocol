"""Frozen causal LMs connected by trainable continuous prefix adapters."""

import torch
from torch import nn


class Compressor(nn.Module):
    def __init__(self, source_dim, slots, width, kind):
        super().__init__()
        self.slots = slots
        self.kind = kind
        if kind == "attention":
            self.queries = nn.Parameter(torch.randn(slots, width) * width**-0.5)
            self.key = nn.Linear(source_dim, width)
            self.value = nn.Linear(source_dim, width)
        elif kind == "random":
            self.register_buffer(
                "projection", torch.randn(source_dim, slots * width) / source_dim**0.5
            )
        elif kind == "mlp":
            self.project = nn.Sequential(
                nn.Linear(source_dim, width), nn.GELU(), nn.Linear(width, slots * width)
            )
        elif kind in {"mean", "linear"}:
            self.project = nn.Linear(source_dim, slots * width)
        else:
            raise ValueError(f"unknown compressor {kind}")

    def forward(self, hidden, mask):
        if self.kind == "attention":
            scores = self.key(hidden) @ self.queries.T / self.queries.size(1) ** 0.5
            weights = scores.masked_fill(
                ~mask.bool().unsqueeze(-1), -torch.inf
            ).softmax(dim=1)
            return weights.transpose(1, 2) @ self.value(hidden)
        if self.kind == "linear":
            pooled = hidden[
                torch.arange(len(hidden), device=hidden.device), mask.sum(1) - 1
            ]
        else:
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        projected = (
            pooled @ self.projection if self.kind == "random" else self.project(pooled)
        )
        return projected.reshape(len(hidden), self.slots, -1)


class FrozenLM:
    def __init__(self, name, revision, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                name, revision=revision, use_safetensors=True, dtype=dtype
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        self.device = device
        self.hidden_size = self.model.config.hidden_size
        self.generation_calls = 0

    def tokenize(self, prompts):
        return self.tokenizer(prompts, padding=True, return_tensors="pt").to(
            self.device
        )

    @torch.no_grad()
    def hidden(self, prompts, layer):
        tokens = self.tokenize(prompts)
        result = self.model.base_model(
            **tokens, output_hidden_states=True, use_cache=False
        )
        return result.hidden_states[layer].float(), tokens.attention_mask

    @torch.no_grad()
    def generate_text(self, prompts, max_new_tokens=8):
        if len(prompts) != 1:
            raise ValueError("text generation expects one prompt")
        self.generation_calls += 1
        tokens = self.tokenize(prompts)
        result = self.model.generate(
            **tokens,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.decode(
            result[0, tokens.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()

    def answer_ids(self, answers):
        ids = [
            self.tokenizer.encode(answer, add_special_tokens=False)
            for answer in answers
        ]
        if any(len(tokens) != 1 for tokens in ids) or len(
            {tokens[0] for tokens in ids}
        ) != len(ids):
            raise ValueError("answers must be distinct single tokens")
        return [tokens[0] for tokens in ids]

    def answer_logits(self, prompts, answer_ids, prefix=None):
        tokens = self.tokenize(prompts)
        embeddings = self.model.get_input_embeddings()(tokens.input_ids)
        mask = tokens.attention_mask
        lengths = mask.sum(1) - 1
        if prefix is not None:
            embeddings = torch.cat((prefix.to(embeddings.dtype), embeddings), dim=1)
            mask = torch.cat((mask.new_ones(prefix.shape[:2]), mask), dim=1)
            lengths += prefix.shape[1]
        # Frozen weights still propagate gradients to the prefix during training.
        result = self.model.base_model(
            inputs_embeds=embeddings, attention_mask=mask, use_cache=False
        )
        final = result.last_hidden_state[
            torch.arange(len(prompts), device=mask.device), lengths
        ]
        head = self.model.get_output_embeddings()
        bias = None if head.bias is None else head.bias[answer_ids]
        return nn.functional.linear(final, head.weight[answer_ids], bias).float()


def channel_value(value, dtype):
    if dtype == "int8":
        return (value.clamp(-1, 1) * 127).round().to(torch.int8)
    return value.to({"float16": torch.float16, "float32": torch.float32}[dtype])


def decode_value(value):
    return value.float() / 127 if value.dtype == torch.int8 else value.float()
