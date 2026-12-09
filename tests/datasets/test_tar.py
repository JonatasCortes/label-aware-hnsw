"""Ranges of a tar archive read separately yield every file exactly once."""

import io
import tarfile

import numpy as np
import pytest

from src.datasets.sources._tar import BLOCK, Member, members, opening


def archive(tar_format: int, names: list[str], seed: int = 0) -> bytes:
    generator = np.random.default_rng(seed)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tar_format) as tar:
        for name in names:
            payload = generator.bytes(int(generator.integers(0, 3 * BLOCK)))
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        directory = tarfile.TarInfo("folder")
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
    return buffer.getvalue()


def read_in_ranges(data: bytes, range_size: int) -> list[Member]:
    found: list[Member] = []
    for start in range(0, len(data), range_size):
        stream = io.BytesIO(data)
        stream.seek(opening(start))
        found.extend(members(stream, opening(start), start, start + range_size,
                             lambda name: not name.endswith(".skip")))
    return found


NAMES = [f"data/{index:03d}.jpg" for index in range(40)] + [
    "data/" + "long_" * 40 + "name.jpg", "data/other.skip", "x" * 99 + "/" + "y" * 60 + ".jpg"]


@pytest.mark.parametrize("tar_format", [tarfile.GNU_FORMAT, tarfile.PAX_FORMAT, tarfile.USTAR_FORMAT])
@pytest.mark.parametrize("range_blocks", [1, 2, 3, 7, 64, 10_000])
def test_ranges_yield_every_file_once(tar_format: int, range_blocks: int) -> None:
    names = NAMES if tar_format != tarfile.USTAR_FORMAT else [n for n in NAMES if len(n) < 100]
    data = archive(tar_format, names)
    expected: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for info in tar:
            handle = tar.extractfile(info)
            if handle is not None:
                expected[info.name] = handle.read()
    found = read_in_ranges(data, range_blocks * BLOCK)
    assert sorted(member.name for member in found) == sorted(expected)
    for member in found:
        if member.name.endswith(".skip"):
            assert member.payload is None
        else:
            assert member.payload == expected[member.name]


def test_offsets_increase_and_start_entries() -> None:
    data = archive(tarfile.GNU_FORMAT, NAMES)
    found = read_in_ranges(data, BLOCK)
    offsets = [member.offset for member in found]
    assert offsets == sorted(offsets) and offsets[0] == 0
    assert all(offset % BLOCK == 0 for offset in offsets)


def test_misaligned_range_is_refused() -> None:
    with pytest.raises(ValueError):
        list(members(io.BytesIO(b""), 0, 100, 1000, lambda _: True))
