"""iNaturalist 2018: photographs of 8,142 species with a natural long tail.

Preparation has two steps.

1. **Extraction** (hours, resumable). The official archive (training and
   validation images together, about 130 GB) is read as a download stream;
   each image is decoded, embedded and discarded, and the vectors are saved
   in shards under ``raw/inaturalist/shards/``. A new run skips every image
   that already has a vector, so an interruption loses at most one shard.
2. **Assembly** (seconds). Shards are joined, rows are sorted by image path
   so the numbering does not depend on how the extraction was split, the
   species id is read from the path (``train_val2018/<group>/<species>/...``)
   and 3 images of each species are held out as queries with a fixed seed.
"""

import io
import logging
import tarfile
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy import int64

from src.core.types import FloatArray, Labels
from src.datasets.dataset import random_ranks_within_class
from src.datasets.sources import Assembled, PreparedSource
from src.datasets.sources._download import ResumableHttpStream, fetch_info
from src.datasets.sources._embedding import MODEL_NAME, ImageEmbedder, unit_length

ARCHIVE_URL = "https://ml-inat-competition-datasets.s3.amazonaws.com/2018/train_val2018.tar.gz"
EXPECTED_IMAGES = 461_939
QUERIES_PER_SPECIES = 3
SPLIT_SEED = 0
SHARD_SIZE = 10_000
BATCH_SIZE = 64
SPECIES_PART = 2
IMAGE_SUFFIXES = (".jpg", ".jpeg")
FAILED_FILE = "failed.txt"
_MEGABYTE = 1 << 20
_REPORT_EVERY_SECONDS = 60.0
_LOGGER = logging.getLogger(__name__)


class INaturalist(PreparedSource):
    """Source of the iNaturalist 2018 dataset (see the module description)."""

    name = "inaturalist"
    description = "iNaturalist 2018, 8,142 species, DINOv2-small, 3 queries per species"

    def assemble(self, data_dir: Path) -> Assembled:
        shards = self.raw_directory(data_dir) / "shards"
        finished = _finished_names(shards)
        if len(finished) < EXPECTED_IMAGES:
            _LOGGER.info("%d of %d images embedded; extracting the rest",
                         len(finished), EXPECTED_IMAGES)
            _extract(shards, finished)
        names, vectors = _read_shards(shards)
        labels: Labels = np.array([int(name.split("/")[SPECIES_PART]) for name in names],
                                  dtype=int64)
        ranks = random_ranks_within_class(labels, np.random.default_rng(SPLIT_SEED))
        _, inverse, sizes = np.unique(labels, return_inverse=True, return_counts=True)
        is_query = ranks < np.minimum(QUERIES_PER_SPECIES, sizes - 1)[inverse]
        failed = shards / FAILED_FILE
        return Assembled(unit_length(vectors), labels, is_query, {
            "model": MODEL_NAME,
            "archive": ARCHIVE_URL,
            "queries_per_species": QUERIES_PER_SPECIES,
            "split_seed": SPLIT_SEED,
            "undecodable_images": len(failed.read_text().splitlines()) if failed.exists() else 0,
        })


SOURCE = INaturalist()


def _finished_names(shards: Path) -> set[str]:
    """Names of the images with a saved vector or known to be undecodable."""
    finished: set[str] = set()
    for path in sorted(shards.glob("shard_*.npz")):
        with np.load(path) as shard:
            finished.update(str(name) for name in shard["names"])
    failed = shards / FAILED_FILE
    if failed.exists():
        finished.update(failed.read_text().splitlines())
    return finished


def _read_shards(shards: Path) -> tuple[list[str], FloatArray]:
    """Join every shard, keep the first vector of each image and sort by name."""
    names: list[str] = []
    parts: list[FloatArray] = []
    for path in sorted(shards.glob("shard_*.npz")):
        with np.load(path) as shard:
            names.extend(str(name) for name in shard["names"])
            parts.append(np.asarray(shard["vectors"], dtype=np.float32))
    if not parts:
        raise FileNotFoundError(f"no shards in {shards}.")
    unique_names, first = np.unique(np.array(names), return_index=True)
    vectors: FloatArray = np.concatenate(parts)[first]
    return [str(name) for name in unique_names], vectors


class _ShardWriter:
    """Collects vectors and saves them in numbered shards that appear only when complete."""

    def __init__(self, directory: Path) -> None:
        self.__directory = directory
        self.__next_index = len(list(directory.glob("shard_*.npz")))
        self.__vectors: list[FloatArray] = []
        self.__names: list[str] = []

    def add(self, vectors: FloatArray, names: list[str]) -> None:
        self.__vectors.append(vectors)
        self.__names.extend(names)
        if len(self.__names) >= SHARD_SIZE:
            self.flush()

    def flush(self) -> None:
        if not self.__names:
            return
        path = self.__directory / f"shard_{self.__next_index:05d}.npz"
        temporary = path.with_suffix(".tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, vectors=np.concatenate(self.__vectors),
                     names=np.array(self.__names))
        temporary.replace(path)
        self.__next_index += 1
        self.__vectors, self.__names = [], []


def _extract(shards: Path, finished: set[str]) -> None:
    """Stream the archive and embed every image not handled yet."""
    from PIL import Image

    shards.mkdir(parents=True, exist_ok=True)
    embedder = ImageEmbedder()
    _LOGGER.info("embedding on %s", embedder.device)
    writer = _ShardWriter(shards)
    images: list[Image.Image] = []
    names: list[str] = []
    last_report = time.perf_counter()
    info = fetch_info(ARCHIVE_URL)
    try:
        with ResumableHttpStream(ARCHIVE_URL, info.size) as stream, \
                tarfile.open(fileobj=stream, mode="r|gz", bufsize=_MEGABYTE) as archive:
            for name, payload in _new_images(archive, finished):
                try:
                    images.append(Image.open(io.BytesIO(payload)).convert("RGB"))
                except (OSError, ValueError):
                    with open(shards / FAILED_FILE, "a") as failed:
                        failed.write(name + "\n")
                    continue
                names.append(name)
                if len(names) == BATCH_SIZE:
                    writer.add(embedder.embed_photos(images), names)
                    images, names = [], []
                if time.perf_counter() - last_report >= _REPORT_EVERY_SECONDS:
                    last_report = time.perf_counter()
                    _LOGGER.info("%.1f%% of the archive read", 100 * stream.position / stream.size)
        if names:
            writer.add(embedder.embed_photos(images), names)
    finally:
        writer.flush()


def _new_images(archive: tarfile.TarFile, finished: set[str]) -> Iterator[tuple[str, bytes]]:
    """Yield the name and bytes of every image of the archive not handled yet."""
    for member in archive:
        # A streamed archive is read once; dropping the member list keeps memory flat.
        # The attribute exists at run time but is missing from the type stubs.
        archive.members = []  # pyright: ignore[reportAttributeAccessIssue]
        if (not member.isfile() or member.name in finished
                or not member.name.lower().endswith(IMAGE_SUFFIXES)):
            continue
        handle = archive.extractfile(member)
        if handle is not None:
            yield member.name, handle.read()
