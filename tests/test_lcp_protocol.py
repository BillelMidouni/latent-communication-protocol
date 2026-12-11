import hashlib
import json
import multiprocessing as mp

import pytest
import torch

from lcp.adapters.base import ChannelSpec
from lcp.network import LatentChannel
from lcp.protocol.message import MAX_PAYLOAD, Message
from lcp.protocol.serialization import (
    MAGIC,
    PREFIX,
    decode,
    encode,
    from_tensor,
    to_tensor,
)
from lcp.protocol.transport import InProcessTransport, PipeTransport

IDS = {"space": "test-space", "encoder": "linear-v1", "adapter": "prefix-v1"}


def send_tensor(connection):
    with connection:
        LatentChannel(PipeTransport(connection)).send(
            from_tensor(torch.ones(2, 3), **IDS)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int8])
def test_serialized_tensor_round_trip(dtype):
    tensor = torch.arange(24, dtype=dtype).reshape(4, 6).T
    channel = LatentChannel(InProcessTransport())
    original = from_tensor(tensor, **IDS)
    assert channel.send(original) > len(original.payload)
    decoded = channel.receive()
    assert decoded == original
    torch.testing.assert_close(to_tensor(decoded), tensor)
    ChannelSpec(**IDS, shape=(6, 4), dtype=original.dtype).validate(decoded)
    with pytest.raises(ValueError, match="channel specification"):
        ChannelSpec(**IDS, shape=(4, 6), dtype=original.dtype).validate(decoded)


def test_pipe_passes_only_bytes_across_processes():
    context = mp.get_context("spawn")
    read, write = context.Pipe(duplex=False)
    process = context.Process(target=send_tensor, args=(write,))
    process.start()
    write.close()
    try:
        assert read.poll(15)
        result = LatentChannel(PipeTransport(read)).receive()
        torch.testing.assert_close(to_tensor(result), torch.ones(2, 3))
        process.join(timeout=15)
        assert process.exitcode == 0
    finally:
        read.close()
        if process.is_alive():
            process.terminate()
        process.join()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", 2),
        ("shape", [2, True]),
        ("shape", [MAX_PAYLOAD, 2]),
        ("shape", [1]),
        ("dtype", "object"),
        ("space", "test space"),
    ],
)
def test_rejects_bad_metadata_even_with_valid_checksum(field, value):
    fields = {**IDS, "version": 1, "shape": [2], "dtype": "int8", field: value}
    header = json.dumps(fields).encode()
    body = header + b"ab"
    with pytest.raises(ValueError):
        decode(PREFIX.pack(MAGIC, len(header), hashlib.sha256(body).digest()) + body)


def test_rejects_corruption_and_truncation():
    frame = encode(Message(**IDS, shape=(2,), dtype="int8", payload=b"ab"))
    for bad in (frame[:-1], frame[:-1] + b"c", b""):
        with pytest.raises(ValueError):
            decode(bad)
