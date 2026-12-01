"""Embeds the iNaturalist 2018 images while they download and keeps no image.

The archive is read as a stream: each image is decoded, embedded and
discarded. Embeddings are saved in shards, so an interrupted run starts again
by skipping the images that already have a vector. The archive is a single
``.tar.gz``, so skipping still downloads that part again.

Examples, from the project root:

    python -m experiments.inaturalist.extract --probe
    python -m experiments.inaturalist.extract --limit 300
    caffeinate -i python -m experiments.inaturalist.extract
"""

import argparse
import io
import tarfile
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
from numpy import float32
from PIL import Image

from experiments.inaturalist.stream import ResumableHttpStream, fetch_info
from src.core.types import FloatArray

ARCHIVE_URL = "https://ml-inat-competition-datasets.s3.amazonaws.com/2018/train_val2018.tar.gz"
MODEL_NAME = "facebook/dinov2-small"
IMAGE_SUFFIXES = (".jpg", ".jpeg")
FAILED_FILE = "failed.txt"
MEGABYTE = 1 << 20
REPORT_EVERY_SECONDS = 30.0

Embedder = Callable[[Sequence[Image.Image]], FloatArray]


class ShardWriter:
    """Collects embeddings and saves them in numbered ``.npz`` shards.

    Parameters
    ----------
    directory : Path
        Folder of the shards. Existing shards are kept and numbering continues.
    shard_size : int
        Number of vectors that triggers saving a shard.
    """

    def __init__(self, directory: Path, shard_size: int) -> None:
        self._directory = directory
        self._shard_size = shard_size
        self._next_index = len(list(directory.glob("shard_*.npz")))
        self._vectors: list[FloatArray] = []
        self._names: list[str] = []

    def add(self, vectors: FloatArray, names: Sequence[str]) -> None:
        """Store a batch and save a shard when enough vectors are waiting."""
        self._vectors.append(vectors)
        self._names.extend(names)
        if len(self._names) >= self._shard_size:
            self.flush()

    def flush(self) -> None:
        """Save the waiting vectors as a shard. The file appears only when complete."""
        if not self._names:
            return
        path = self._directory / f"shard_{self._next_index:05d}.npz"
        temporary = path.with_suffix(".tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, vectors=np.concatenate(self._vectors),
                     names=np.array(self._names))
        temporary.replace(path)
        self._next_index += 1
        self._vectors, self._names = [], []


def load_finished_names(directory: Path) -> set[str]:
    """Return the names of the images that need no more work.

    These are the images with a saved vector and the ones already known to
    be undecodable.
    """
    finished: set[str] = set()
    for path in sorted(directory.glob("shard_*.npz")):
        with np.load(path) as shard:
            finished.update(shard["names"].tolist())
    failed = directory / FAILED_FILE
    if failed.exists():
        finished.update(failed.read_text().splitlines())
    return finished


def iter_new_images(archive: tarfile.TarFile, finished: set[str]) -> Iterator[tuple[str, bytes]]:
    """Yield the name and the bytes of each image not embedded yet."""
    for member in archive:
        archive.members = []  # type: ignore
        if not member.isfile() or member.name in finished:
            continue
        if not member.name.lower().endswith(IMAGE_SUFFIXES):
            continue
        handle = archive.extractfile(member)
        if handle is not None:
            yield member.name, handle.read()


def decode_image(payload: bytes) -> Image.Image | None:
    """Decode a JPEG into RGB, or return ``None`` when it is corrupted."""
    try:
        return Image.open(io.BytesIO(payload)).convert("RGB")
    except (OSError, ValueError):
        return None


def build_dinov2_embedder(model_name: str) -> Embedder:
    """Load DINOv2 and return a function that embeds a batch of images.

    Vectors have unit length. Images are resized to 256 pixels, cropped to
    224 and normalized as DINOv2 expects.

    Parameters
    ----------
    model_name : str
        Name of the model on the Hugging Face Hub.

    Returns
    -------
    Embedder
        Maps a list of RGB images to a matrix of shape ``(n, dimension)``.
    """
    import torch
    from torchvision import transforms  # type: ignore
    from transformers import AutoModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(  # type: ignore
        model_name).to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize(
            256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    print(f"device: {device}", flush=True)

    def embed(images: Sequence[Image.Image]) -> FloatArray:
        batch = torch.stack([preprocess(image)
                            for image in images]).to(device)  # type: ignore
        with torch.inference_mode():
            output = model(pixel_values=batch).pooler_output  # type: ignore
            unit = torch.nn.functional.normalize(output, dim=1)  # type: ignore
        return unit.cpu().numpy().astype(float32)

    return embed


def measure_speed(url: str, megabytes: int) -> None:
    """Download the start of the archive and print the speed and a time estimate."""
    info = fetch_info(url)
    print(f"archive: {info.size / 1e9:.1f} GB, "
          f"resume supported: {info.supports_ranges}", flush=True)
    received, started = 0, time.perf_counter()
    with ResumableHttpStream(url, info.size) as stream:
        while received < megabytes * MEGABYTE:
            chunk = stream.read(MEGABYTE)
            if not chunk:
                break
            received += len(chunk)
    speed = received / (time.perf_counter() - started)
    hours = info.size / speed / 3600
    print(
        f"speed: {speed / MEGABYTE:.2f} MB/s -> whole archive in about {hours:.1f} h")


def run_extraction(url: str, directory: Path, embedder: Embedder, batch_size: int,
                   shard_size: int, limit: int | None) -> int:
    """Embed every image of the archive that has no saved vector yet.

    Parameters
    ----------
    url : str
        Address of the archive.
    directory : Path
        Folder of the shards and of the list of undecodable images.
    embedder : Embedder
        Turns a batch of images into vectors.
    batch_size : int
        Images embedded at once.
    shard_size : int
        Vectors per saved shard.
    limit : int | None
        Stop after this many new images. ``None`` reads the whole archive.

    Returns
    -------
    int
        Number of images embedded in this run.
    """
    directory.mkdir(parents=True, exist_ok=True)
    finished = load_finished_names(directory)
    print(f"{len(finished)} images already handled", flush=True)
    info = fetch_info(url)
    writer = ShardWriter(directory, shard_size)
    images: list[Image.Image] = []
    names: list[str] = []
    embedded, last_report = 0, time.perf_counter()
    started = last_report

    def embed_waiting() -> None:
        nonlocal embedded
        writer.add(embedder(images), names)
        embedded += len(names)
        images.clear()
        names.clear()

    try:
        with ResumableHttpStream(url, info.size) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz", bufsize=MEGABYTE) as archive:
                for name, payload in iter_new_images(archive, finished):
                    image = decode_image(payload)
                    if image is None:
                        with open(directory / FAILED_FILE, "a") as failed:
                            failed.write(name + "\n")
                        continue
                    images.append(image)
                    names.append(name)
                    if len(names) == batch_size:
                        embed_waiting()
                        if time.perf_counter() - last_report >= REPORT_EVERY_SECONDS:
                            last_report = time.perf_counter()
                            print_progress(stream, embedded,
                                           last_report - started)
                    if limit is not None and embedded + len(names) >= limit:
                        break
        if names:
            embed_waiting()
    finally:
        writer.flush()
    return embedded


def print_progress(stream: ResumableHttpStream, embedded: int, elapsed: float) -> None:
    """Print how much of the archive was read and the estimated time left."""
    fraction = stream.position / stream.size
    remaining_hours = elapsed * (1 - fraction) / fraction / 3600
    print(f"{fraction:6.1%} of the archive, {embedded} new images, "
          f"about {remaining_hours:.1f} h left", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", action="store_true",
                        help="only measure the download speed")
    parser.add_argument("--probe-mb", type=int, default=300)
    parser.add_argument("--url", default=ARCHIVE_URL)
    parser.add_argument("--output", type=Path,
                        default=Path("data/inaturalist/shards"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shard-size", type=int, default=10_000)
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many new images (for a quick test)")
    args = parser.parse_args()

    if args.probe:
        measure_speed(args.url, args.probe_mb)
        return
    embedder = build_dinov2_embedder(args.model)
    total = run_extraction(args.url, args.output, embedder, args.batch_size,
                           args.shard_size, args.limit)
    print(f"done: {total} new images embedded")


if __name__ == "__main__":
    main()
