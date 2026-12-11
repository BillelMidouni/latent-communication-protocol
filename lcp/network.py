"""Message exchange over a byte transport."""

from .protocol.message import Message
from .protocol.serialization import decode, encode
from .protocol.transport import Transport


class LatentChannel:
    def __init__(self, transport: Transport):
        self.transport = transport

    def send(self, message: Message) -> int:
        frame = encode(message)
        self.transport.send(frame)
        return len(frame)

    def receive(self) -> Message:
        return decode(self.transport.receive())
