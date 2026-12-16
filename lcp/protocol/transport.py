"""In-process queue and multiprocessing connection transports."""

from multiprocessing.connection import Connection
from queue import Queue
from typing import Protocol

from .serialization import MAX_FRAME


class Transport(Protocol):
    def send(self, frame: bytes) -> None: ...
    def receive(self) -> bytes: ...


class InProcessTransport:
    def __init__(self):
        self.queue: Queue[bytes] = Queue()

    def send(self, frame: bytes) -> None:
        if len(frame) > MAX_FRAME:
            raise ValueError("frame exceeds size limit")
        self.queue.put(frame)

    def receive(self) -> bytes:
        return self.queue.get()


class PipeTransport:
    def __init__(self, connection: Connection):
        self.connection = connection

    def send(self, frame: bytes) -> None:
        if len(frame) > MAX_FRAME:
            raise ValueError("frame exceeds size limit")
        self.connection.send_bytes(frame)

    def receive(self) -> bytes:
        return self.connection.recv_bytes(MAX_FRAME)
