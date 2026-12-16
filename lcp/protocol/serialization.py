"""Bounded framing for raw little-endian tensor bytes and JSON metadata."""

import hashlib
import hmac
import json
import struct
import sys
from dataclasses import asdict

import torch

from .message import MAX_PAYLOAD, Message

MAX_HEADER = 1024
PREFIX = struct.Struct("!4sH32s")
MAGIC = b"LCP1"
MAX_FRAME = PREFIX.size + MAX_HEADER + MAX_PAYLOAD
TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "int8": torch.int8}


def encode(message: Message) -> bytes:
    metadata = asdict(message)
    payload = metadata.pop("payload")
    header = json.dumps(metadata, separators=(",", ":"), sort_keys=True).encode()
    body = header + payload
    return PREFIX.pack(MAGIC, len(header), hashlib.sha256(body).digest()) + body


def decode(frame: bytes) -> Message:
    if not PREFIX.size <= len(frame) <= MAX_FRAME:
        raise ValueError("invalid frame length")
    magic, size, checksum = PREFIX.unpack_from(frame)
    if magic != MAGIC or not 1 <= size <= min(MAX_HEADER, len(frame) - PREFIX.size):
        raise ValueError("invalid frame header")
    body = frame[PREFIX.size :]
    if not hmac.compare_digest(checksum, hashlib.sha256(body).digest()):
        raise ValueError("invalid frame checksum")
    try:
        metadata = json.loads(body[:size])
        if set(metadata) != {
            "space",
            "encoder",
            "adapter",
            "shape",
            "dtype",
            "version",
        }:
            raise ValueError("invalid metadata fields")
        if not isinstance(metadata["shape"], list):
            raise TypeError("invalid shape encoding")
        metadata["shape"] = tuple(metadata["shape"])
        return Message(payload=body[size:], **metadata)
    except (TypeError, KeyError, RecursionError) as error:
        raise ValueError("invalid frame metadata") from error


def from_tensor(
    tensor: torch.Tensor, *, space: str, encoder: str, adapter: str
) -> Message:
    if sys.byteorder != "little":
        raise RuntimeError("tensor conversion requires a little-endian host")
    dtype = str(tensor.dtype).removeprefix("torch.")
    if (
        dtype not in TORCH_DTYPES
        or tensor.numel() * tensor.element_size() > MAX_PAYLOAD
    ):
        raise ValueError("unsupported dtype or oversized tensor")
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return Message(space, encoder, adapter, tuple(tensor.shape), dtype, data)


def to_tensor(message: Message) -> torch.Tensor:
    if sys.byteorder != "little":
        raise RuntimeError("tensor conversion requires a little-endian host")
    return torch.frombuffer(
        bytearray(message.payload), dtype=TORCH_DTYPES[message.dtype]
    ).reshape(message.shape)
