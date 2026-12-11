"""Receiver-side compatibility checks for a negotiated tensor channel."""

from dataclasses import dataclass

from lcp.protocol.message import Message


@dataclass(frozen=True)
class ChannelSpec:
    space: str
    encoder: str
    adapter: str
    shape: tuple[int, ...]
    dtype: str

    def validate(self, message: Message) -> None:
        expected = (self.space, self.encoder, self.adapter, self.shape, self.dtype)
        actual = (
            message.space,
            message.encoder,
            message.adapter,
            message.shape,
            message.dtype,
        )
        if expected != actual:
            raise ValueError("message does not match receiver channel specification")
