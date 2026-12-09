"""Places-LT: scene photographs of 365 classes with a long tail (Liu et al., 2019).

Places-LT is a subset of Places365 defined by two published lists: 62,500
training images (5 to 4,980 per class) and 36,500 test images (100 per class,
taken from the Places365 validation set). The training images form the base
and the test images the queries.

Preparation has two steps.

1. **Extraction** (about an hour, resumable). The lists are downloaded at a
   fixed commit and checked against their SHA-256. The images are inside two
   uncompressed archives of Places365 (26 GB and 0.5 GB). Fetching each image
   separately would take days, so both archives are read whole, split into
   64 MiB parts downloaded by several connections at once. Each part is read
   as a tar archive from its first byte (see ``_tar``); the listed images are
   decoded on the download threads and embedded on the main thread, and the
   vectors of each part are saved in a file of their own once the part is
   complete. A new run skips the parts already saved, so an interruption
   loses at most the parts in progress.
2. **Assembly** (seconds). Base rows come first, then query rows, each sorted
   by their path in the lists. Labels are the ones of the lists. They number
   the classes in the lists' alphabetical order, which swaps 5 classes with
   respect to the official Places365 numbering; only equality of labels
   matters here. If more than 0.1% of the images of either split are missing
   or cannot be decoded, preparation stops.
"""

import hashlib
import io
import json
import logging
import queue
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import numpy as np
from numpy import float32, int64

from src.core.types import FloatArray
from src.datasets.sources import Assembled, PreparedSource
from src.datasets.sources._download import TIMEOUT_SECONDS, ResumableHttpStream, fetch_info
from src.datasets.sources._embedding import MODEL_NAME, ImageEmbedder, unit_length
from src.datasets.sources._tar import members, opening

if TYPE_CHECKING:
    from PIL.Image import Image

LIST_COMMIT = "f162adef63fdf592d0b8a0f6e52bc481fc08785f"
LIST_URL = ("https://raw.githubusercontent.com/facebookresearch/classifier-balancing/"
            "{commit}/data/Places_LT/Places_LT_{split}.txt")
LIST_SHA256 = {
    "train": "726c4871dcbf07ce2f857703bfe32e9a83ffbf52d704239f6d95c4f4f4c247f7",
    "test": "44eee8441c8098c59195465abede425721bc35525d75209f9433b161a6eb37bc",
}
CHUNK_SIZE = 64 << 20
WORKERS = 8
BATCH_SIZE = 64
MAX_MISSING_FRACTION = 0.001
CHUNKS_FOLDER = "chunks"
LAYOUT_FILE = "layout.json"
_QUEUED_BATCHES = 16
_REPORT_EVERY_SECONDS = 60.0
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Archive:
    """One Places365 archive holding images of one split of the lists.

    Attributes
    ----------
    name : str
        Short name, used in the names of the saved parts.
    url : str
        Address of the archive.
    size : int
        Size in bytes when the lists were pinned.
    split : str
        Split of the lists whose images it holds (``train`` or ``test``).
    """

    name: str
    url: str
    size: int
    split: str

    def member_key(self, member: str) -> str:
        """Return the key that matches an archive member with its list entry."""
        if self.split == "train":
            # data_256/a/apartment_building/outdoor/00000001.jpg -> apartment_building-outdoor/00000001.jpg
            parts = member.split("/")
            return "-".join(parts[2:-1]) + "/" + parts[-1]
        return member.rsplit("/", 1)[-1]

    def list_key(self, path: str) -> str:
        """Return the key of a list entry (``train/<class>/<file>`` or ``val/<class>/<file>``)."""
        if self.split == "train":
            return path.split("/", 1)[1]
        return path.rsplit("/", 1)[-1]


ARCHIVES = (
    Archive("val", "https://data.csail.mit.edu/places/places365/val_256.tar", 525_158_400, "test"),
    Archive("train", "https://data.csail.mit.edu/places/places365/train_256_places365standard.tar",
            26_103_685_120, "train"),
)


@dataclass(frozen=True)
class Chunk:
    """A byte range of an archive, extracted and saved as one unit."""

    archive: Archive
    index: int
    start: int
    end: int

    @property
    def file_name(self) -> str:
        """Name of the file that holds the vectors of this part."""
        return f"{self.archive.name}_{self.index:05d}.npz"


OpenRange = Callable[[Archive, int], BinaryIO]
Embed = Callable[["Sequence[Image]"], FloatArray]


class PlacesLT(PreparedSource):
    """Source of the Places-LT dataset (see the module description)."""

    name = "places_lt"
    description = "Places-LT, 365 scene classes, DINOv2-small, 100 queries per class"

    def assemble(self, data_dir: Path) -> Assembled:
        raw = self.raw_directory(data_dir)
        lists = {split: _read_list(raw, split) for split in LIST_SHA256}
        directory = raw / CHUNKS_FOLDER
        chunks = split_into_chunks(ARCHIVES, CHUNK_SIZE)
        _check_layout(directory, ARCHIVES, CHUNK_SIZE)
        missing = [chunk for chunk in chunks if not (directory / chunk.file_name).exists()]
        if missing:
            _LOGGER.info("%d of %d parts extracted; extracting the rest",
                         len(chunks) - len(missing), len(chunks))
            for archive in ARCHIVES:
                if fetch_info(archive.url).size != archive.size:
                    raise RuntimeError(f"{archive.url} changed size; the dataset is not the pinned one.")
            embedder = ImageEmbedder()
            _LOGGER.info("embedding on %s", embedder.device)
            extract(directory, missing, listed_images(lists), _open_remote_range,
                     embedder.embed_photos, WORKERS)
        return join_parts(lists, directory)


SOURCE = PlacesLT()


def _read_list(raw: Path, split: str) -> list[tuple[str, int]]:
    """Return the entries (path, label) of a list, downloading it if needed."""
    path = raw / f"Places_LT_{split}.txt"
    if not path.exists() or _sha256(path.read_bytes()) != LIST_SHA256[split]:
        url = LIST_URL.format(commit=LIST_COMMIT, split=split)
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
            content: bytes = response.read()
        if _sha256(content) != LIST_SHA256[split]:
            raise RuntimeError(f"{url} does not have the pinned content.")
        raw.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
    entries: list[tuple[str, int]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            image, label = line.split()
            entries.append((image, int(label)))
    return entries


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def listed_images(lists: dict[str, list[tuple[str, int]]]) -> dict[str, dict[str, str]]:
    """For each archive, map the key of every listed image to its path in the lists."""
    return {archive.name: {archive.list_key(path): path for path, _ in lists[archive.split]}
            for archive in ARCHIVES}


def split_into_chunks(archives: Sequence[Archive], chunk_size: int) -> list[Chunk]:
    """Split every archive into ranges of ``chunk_size`` bytes (a multiple of 512)."""
    return [Chunk(archive, index, start, min(start + chunk_size, archive.size))
            for archive in archives
            for index, start in enumerate(range(0, archive.size, chunk_size))]


def _check_layout(directory: Path, archives: Sequence[Archive], chunk_size: int) -> None:
    """Refuse to mix parts cut in different ways; record the layout on first use."""
    layout: dict[str, object] = {
        "chunk_size": chunk_size,
        "archives": {archive.name: [archive.url, archive.size] for archive in archives}}
    path = directory / LAYOUT_FILE
    if path.exists():
        if json.loads(path.read_text()) != layout:
            raise RuntimeError(f"{directory} holds parts cut differently; delete it to start over.")
        return
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layout, indent=2))


def _open_remote_range(archive: Archive, start: int) -> BinaryIO:
    """Open a buffered download of ``archive`` from byte ``start`` to its end."""
    return io.BufferedReader(ResumableHttpStream(archive.url, archive.size, start=start),
                             buffer_size=1 << 20)


@dataclass(frozen=True, eq=False)
class _Batch:
    chunk: Chunk
    names: list[str]
    images: "list[Image]"


@dataclass(frozen=True, eq=False)
class _ChunkEnd:
    chunk: Chunk
    failed: list[str]
    error: BaseException | None


def extract(directory: Path, chunks: Sequence[Chunk], targets: dict[str, dict[str, str]],
             open_range: OpenRange, embed: Embed, workers: int) -> None:
    """Extract and embed the listed images of every part, saving each part when complete.

    Download threads read the parts and decode the images; this thread embeds
    them, since the model is not shared between threads.

    Raises
    ------
    RuntimeError
        When some parts failed; the others are saved.
    """
    directory.mkdir(parents=True, exist_ok=True)
    tasks: queue.Queue[Chunk] = queue.Queue()
    for chunk in chunks:
        tasks.put(chunk)
    output: queue.Queue[_Batch | _ChunkEnd] = queue.Queue(maxsize=_QUEUED_BATCHES)
    stop = threading.Event()
    for _ in range(min(workers, len(chunks))):
        threading.Thread(target=_download_worker, args=(tasks, output, stop, targets, open_range),
                         daemon=True).start()
    vectors: dict[str, list[FloatArray]] = {}
    names: dict[str, list[str]] = {}
    failures: list[str] = []
    remaining, embedded, done_bytes = len(chunks), 0, 0
    started = last_report = time.perf_counter()
    try:
        while remaining:
            item = output.get()
            key = item.chunk.file_name
            if isinstance(item, _Batch):
                vectors.setdefault(key, []).append(embed(item.images))
                names.setdefault(key, []).extend(item.names)
                embedded += len(item.names)
            else:
                remaining -= 1
                done_bytes += item.chunk.end - item.chunk.start
                chunk_vectors, chunk_names = vectors.pop(key, []), names.pop(key, [])
                if item.error is not None:
                    _LOGGER.error("part %s failed: %r", item.chunk.file_name, item.error)
                    failures.append(item.chunk.file_name)
                else:
                    _save_chunk(directory / item.chunk.file_name, chunk_names, chunk_vectors, item.failed)
            if time.perf_counter() - last_report >= _REPORT_EVERY_SECONDS:
                last_report = time.perf_counter()
                _LOGGER.info("%d of %d parts done, %d images embedded, %.1f MB/s",
                             len(chunks) - remaining, len(chunks), embedded,
                             done_bytes / (last_report - started) / 1e6)
    finally:
        stop.set()
    if failures:
        raise RuntimeError(f"{len(failures)} of {len(chunks)} parts failed ({', '.join(failures[:5])}...); "
                           "run again to retry them.")


def _download_worker(tasks: "queue.Queue[Chunk]", output: "queue.Queue[_Batch | _ChunkEnd]",
                     stop: threading.Event, targets: dict[str, dict[str, str]],
                     open_range: OpenRange) -> None:
    while not stop.is_set():
        try:
            chunk = tasks.get_nowait()
        except queue.Empty:
            return
        failed: list[str] = []
        try:
            for batch in _decoded_batches(chunk, targets[chunk.archive.name], open_range, failed, stop):
                output.put(batch)
        except Exception as error:  # reported to the main thread, which goes on with other parts
            output.put(_ChunkEnd(chunk, [], error))
        else:
            output.put(_ChunkEnd(chunk, failed, None))


def _decoded_batches(chunk: Chunk, target: dict[str, str], open_range: OpenRange,
                     failed: list[str], stop: threading.Event) -> Iterator[_Batch]:
    """Yield the listed images of a part, decoded, in batches; record undecodable ones in ``failed``."""
    from PIL import Image as pillow

    archive = chunk.archive
    begin = opening(chunk.start)
    images: "list[Image]" = []
    names: list[str] = []
    with open_range(archive, begin) as stream:
        for member in members(stream, begin, chunk.start, chunk.end,
                              lambda name: archive.member_key(name) in target):
            if stop.is_set():
                raise RuntimeError("stopped.")
            if member.payload is None:
                continue
            path = target[archive.member_key(member.name)]
            try:
                images.append(pillow.open(io.BytesIO(member.payload)).convert("RGB"))
            except (OSError, ValueError):
                failed.append(path)
                continue
            names.append(path)
            if len(names) == BATCH_SIZE:
                yield _Batch(chunk, names, images)
                images, names = [], []
    if names:
        yield _Batch(chunk, names, images)


def _save_chunk(path: Path, names: list[str], vectors: list[FloatArray], failed: list[str]) -> None:
    """Write the vectors of a part; the file appears only when complete."""
    matrix: FloatArray = np.concatenate(vectors) if vectors else np.zeros((0, 0), float32)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, vectors=matrix, names=np.array(names, dtype=str),
                 failed=np.array(failed, dtype=str))
    temporary.replace(path)


def join_parts(lists: dict[str, list[tuple[str, int]]], directory: Path) -> Assembled:
    """Join the saved parts into base rows then query rows, each sorted by path."""
    found: dict[str, FloatArray] = {}
    undecodable: set[str] = set()
    for path in sorted(directory.glob("*.npz")):
        with np.load(path) as part:
            undecodable.update(str(name) for name in part["failed"])
            for name, vector in zip(part["names"], np.asarray(part["vectors"], dtype=float32)):
                found.setdefault(str(name), vector)
    rows: list[FloatArray] = []
    labels: list[int] = []
    is_query: list[bool] = []
    missing: dict[str, int] = {}
    for split in ("train", "test"):
        entries = sorted(lists[split])
        absent = [image for image, _ in entries if image not in found]
        missing[split] = len(absent)
        if len(absent) > MAX_MISSING_FRACTION * len(entries):
            raise RuntimeError(f"{len(absent)} of {len(entries)} {split} images are missing "
                               f"(e.g. {absent[:3]}); the limit is {MAX_MISSING_FRACTION:.1%}.")
        for image, label in entries:
            if image in found:
                rows.append(found[image])
                labels.append(label)
                is_query.append(split == "test")
    return Assembled(unit_length(np.stack(rows)), np.array(labels, dtype=int64),
                     np.array(is_query), {
        "model": MODEL_NAME,
        "lists": LIST_URL.format(commit=LIST_COMMIT, split="{train,test}"),
        "list_sha256": LIST_SHA256,
        "archives": [archive.url for archive in ARCHIVES],
        "missing_images": missing,
        "undecodable_images": len(undecodable),
        "labels": "as in the Places-LT lists (alphabetical class order; 5 classes are "
                  "numbered differently from the official Places365 list)",
    })
