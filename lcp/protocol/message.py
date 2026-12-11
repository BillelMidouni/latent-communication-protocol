"""Version 1 latent tensor envelope."""

import re
from dataclasses import dataclass
from math import prod

VERSION = 1
MAX_PAYLOAD = 4 * 1024 * 1024
DTYPE_BYTES = {"float32": 4, "float16": 2, "int8": 1}


@dataclass(frozen=True)
class Message:
    space: str
    encoder: str
    adapter: str
    shape: tuple[int, ...]
    dtype: str
    payload: bytes
    version: int = VERSION

    def __post_init__(self):
        if type(self.version) is not int or self.version != VERSION:
            raise ValueError("unsupported protocol version")
        for identifier in (self.space, self.encoder, self.adapter):
            if not isinstance(identifier, str) or not re.fullmatch(
                r"[a-zA-Z0-9._/-]{1,128}", identifier
            ):
                raise ValueError("invalid representation identifier")
        if (
            not isinstance(self.shape, tuple)
            or not 1 <= len(self.shape) <= 4
            or any(type(n) is not int or not 1 <= n <= MAX_PAYLOAD for n in self.shape)
        ):
            raise ValueError("invalid tensor shape")
        if not isinstance(self.dtype, str) or self.dtype not in DTYPE_BYTES:
            raise ValueError("unsupported dtype")
        expected = prod(self.shape) * DTYPE_BYTES[self.dtype]
        if not isinstance(self.payload, bytes) or expected > MAX_PAYLOAD:
            raise ValueError("invalid or oversized payload")
        if len(self.payload) != expected:
            raise ValueError("payload length does not match shape and dtype")
