"""Reading the files of an uncompressed tar archive from any point of it.

A large archive can be downloaded faster as several byte ranges read at the
same time. ``tarfile`` can only start at the beginning of an archive, so this
module reads the format directly: a tar archive is a sequence of 512-byte
blocks, each file being one header block followed by its data rounded up to
whole blocks. A file may be preceded by records that carry its long name
(GNU ``L``) or extended attributes (PAX ``x``); a file and the records before
it form one *entry*.

Each entry belongs to the range in which its first block starts. A range reads
past its end to finish its last entry and stops before the next one, so that a
set of adjacent ranges yields every file exactly once. To find where its first
entry starts, a range is read from a little before its start (``opening``):
it skips blocks until it finds a valid header (the ``ustar`` magic and a
correct checksum) and walks from there, so a name record that begins just
before the range is seen and its file is left to the previous range.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import BinaryIO

BLOCK = 512
LOOKBACK = 64 * BLOCK
_NAME = slice(0, 100)
_SIZE = slice(124, 136)
_CHECKSUM = slice(148, 156)
_TYPE = 156
_MAGIC = slice(257, 262)
_POSIX_MAGIC = slice(257, 263)
_PREFIX = slice(345, 500)
_REGULAR = (b"0", b"\x00", b"7")
_GNU_LONG_NAME = b"L"
_PAX_HEADER = b"x"
_RECORDS_BEFORE_FILE = (b"L", b"K", b"x")
_SKIP_SIZE = 1 << 20


@dataclass(frozen=True)
class Member:
    """A regular file of the archive.

    Attributes
    ----------
    offset : int
        Byte of the archive where the file's entry starts.
    name : str
        Path of the file inside the archive.
    payload : bytes | None
        Content of the file, or ``None`` when it was not requested.
    """

    offset: int
    name: str
    payload: bytes | None


def opening(start: int) -> int:
    """Return the byte from which the range starting at ``start`` must be read."""
    return max(0, start - LOOKBACK)


def is_header(block: bytes) -> bool:
    """Return whether a 512-byte block is a valid tar header."""
    if len(block) != BLOCK or block[_MAGIC] != b"ustar":
        return False
    try:
        stored = int(block[_CHECKSUM].strip(b"\x00 ") or b"0", 8)
    except ValueError:
        return False
    computed = sum(block[:_CHECKSUM.start]) + 8 * ord(" ") + sum(block[_CHECKSUM.stop:])
    return stored == computed


def members(stream: BinaryIO, opened_at: int, start: int, end: int,
            wanted: Callable[[str], bool]) -> Iterator[Member]:
    """Yield the regular files whose entry starts in ``[start, end)``.

    Parameters
    ----------
    stream : BinaryIO
        The archive, positioned at byte ``opened_at`` and readable past ``end``.
    opened_at : int
        Byte where the stream is positioned: ``opening(start)``, or any
        multiple of 512 not after ``start``.
    start, end : int
        Byte range; ``start`` must be a multiple of 512.
    wanted : Callable[[str], bool]
        Whether the content of a file with that name should be read; other
        files are skipped and yielded with ``payload`` set to ``None``.

    Yields
    ------
    Member
        Each regular file, in archive order.

    Raises
    ------
    ValueError
        When the range is misaligned or the archive is corrupt.
    """
    if start % BLOCK or opened_at % BLOCK or opened_at > start:
        raise ValueError("ranges must be aligned to 512 bytes and opened before their start.")
    offset = opened_at
    block = _read_exactly(stream, BLOCK)
    while len(block) == BLOCK and not is_header(block):
        offset += BLOCK
        if offset >= end:
            return
        block = _read_exactly(stream, BLOCK)
    entry_start = offset
    long_name: str | None = None
    while True:
        if len(block) < BLOCK or not any(block):
            return  # end of the archive
        if not is_header(block):
            raise ValueError(f"no valid tar header at byte {offset}.")
        size = int(block[_SIZE].strip(b"\x00 ") or b"0", 8)
        padded = -(-size // BLOCK) * BLOCK
        kind = block[_TYPE:_TYPE + 1]
        finished = kind not in _RECORDS_BEFORE_FILE
        if kind == _GNU_LONG_NAME:
            long_name = _read_exactly(stream, padded)[:size].split(b"\x00", 1)[0].decode()
        elif kind == _PAX_HEADER:
            long_name = _pax_path(_read_exactly(stream, padded)[:size]) or long_name
        elif finished and kind in _REGULAR and entry_start >= start:
            name = long_name if long_name is not None else _header_name(block)
            if wanted(name):
                yield Member(entry_start, name, _read_exactly(stream, padded)[:size])
            else:
                _skip(stream, padded)
                yield Member(entry_start, name, None)
        else:
            _skip(stream, padded)
        offset += BLOCK + padded
        if finished:
            long_name = None
            entry_start = offset
            if offset >= end:
                return
        block = _read_exactly(stream, BLOCK)


def _header_name(block: bytes) -> str:
    name = block[_NAME].split(b"\x00", 1)[0].decode()
    # Only POSIX headers ("ustar" then a zero byte) have a path prefix; GNU
    # headers ("ustar" then a space) keep other fields in those bytes.
    if block[_POSIX_MAGIC] == b"ustar\x00":
        prefix = block[_PREFIX].split(b"\x00", 1)[0].decode()
        if prefix:
            return f"{prefix}/{name}"
    return name


def _pax_path(records: bytes) -> str | None:
    """Return the ``path`` of a PAX extended header, made of ``"<length> key=value\\n"`` records."""
    position = 0
    path: str | None = None
    while position < len(records):
        space = records.find(b" ", position)
        if space < 0:
            break
        length = int(records[position:space])
        key, _, value = records[space + 1:position + length - 1].partition(b"=")
        if key == b"path":
            path = value.decode()
        position += length
    return path


def _read_exactly(stream: BinaryIO, count: int) -> bytes:
    parts: list[bytes] = []
    remaining = count
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            break
        parts.append(part)
        remaining -= len(part)
    return b"".join(parts)


def _skip(stream: BinaryIO, count: int) -> None:
    remaining = count
    while remaining > 0:
        part = stream.read(min(remaining, _SKIP_SIZE))
        if not part:
            return
        remaining -= len(part)
