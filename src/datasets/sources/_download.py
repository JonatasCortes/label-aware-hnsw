"""Download of a large remote file read as a stream that survives dropped connections."""

import http.client
import io
import time
import urllib.error
import urllib.request
from collections.abc import Buffer, Callable
from dataclasses import dataclass

TIMEOUT_SECONDS = 60.0
LONGEST_WAIT_SECONDS = 60.0


@dataclass(frozen=True)
class RemoteFile:
    """What the server says about a file.

    Attributes
    ----------
    size : int
        Size in bytes.
    supports_ranges : bool
        Whether the server can resume a download from a given byte.
    """

    size: int
    supports_ranges: bool


def fetch_info(url: str) -> RemoteFile:
    """Ask the server for the size of a file and whether it can resume.

    Parameters
    ----------
    url : str
        Address of the file.

    Returns
    -------
    RemoteFile
        Size and resume support of the file.
    """
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        length = response.headers.get("Content-Length")
        ranges = response.headers.get("Accept-Ranges", "")
    if length is None:
        raise ValueError("the server did not report the size of the file.")
    return RemoteFile(int(length), ranges.lower() == "bytes")


def _is_permanent(error: Exception) -> bool:
    return isinstance(error, urllib.error.HTTPError) and error.code < 500


class ResumableHttpStream(io.RawIOBase):
    """Reads a remote file sequentially, reconnecting when the connection drops.

    After a failure the download restarts from the first byte not received
    yet, so the reader never notices. Only forward reading is supported.

    Parameters
    ----------
    url : str
        Address of the file.
    size : int
        Size of the file in bytes, from ``fetch_info``.
    max_retries : int, default 30
        Consecutive failures accepted before giving up. The counter restarts
        after every successful read.
    sleep : Callable[[float], None], default time.sleep
        Waits between attempts. Replaceable in tests.
    start : int, default 0
        Byte of the file where reading begins, so several streams can read
        different parts of the same file at the same time.
    """

    def __init__(self, url: str, size: int, max_retries: int = 30,
                 sleep: Callable[[float], None] = time.sleep, start: int = 0) -> None:
        super().__init__()
        self._url = url
        self._size = size
        self._max_retries = max_retries
        self._sleep = sleep
        self._position = start
        self._response: http.client.HTTPResponse | None = None

    @property
    def position(self) -> int:
        """Byte of the file that the next read returns."""
        return self._position

    @property
    def size(self) -> int:
        """Size of the remote file in bytes."""
        return self._size

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer) -> int:
        view = memoryview(buffer).cast("B")
        if self._position >= self._size or len(view) == 0:
            return 0
        failures = 0
        while True:
            try:
                count = self._connection().readinto(view)
            except (OSError, http.client.HTTPException) as error:
                if _is_permanent(error):
                    raise
                self._drop_connection()
                failures = self._register_failure(failures, error)
                continue
            if count:
                self._position += count
                return count
            self._drop_connection()
            failures = self._register_failure(
                failures, ConnectionError("connection closed early."))

    def close(self) -> None:
        self._drop_connection()
        super().close()

    def _connection(self) -> http.client.HTTPResponse:
        if self._response is None:
            request = urllib.request.Request(
                self._url, headers={"Range": f"bytes={self._position}-"})
            response: http.client.HTTPResponse = urllib.request.urlopen(
                request, timeout=TIMEOUT_SECONDS)
            if response.status != 206:
                response.close()
                raise RuntimeError(
                    f"expected a partial response, got status {response.status}.")
            self._response = response
        return self._response

    def _drop_connection(self) -> None:
        if self._response is not None:
            self._response.close()
            self._response = None

    def _register_failure(self, failures: int, error: Exception) -> int:
        failures += 1
        if failures > self._max_retries:
            raise ConnectionError(
                f"download failed {failures} times in a row.") from error
        self._sleep(min(2.0 ** failures, LONGEST_WAIT_SECONDS))
        return failures
