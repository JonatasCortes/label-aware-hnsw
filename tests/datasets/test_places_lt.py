"""Places-LT is extracted part by part from local fake archives, resumed after failures and assembled."""

import hashlib
import io
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import numpy as np
import pytest

from src.core.types import FloatArray
from src.datasets import prepare, source
from src.datasets.sources import places_lt
from src.datasets.sources._download import RemoteFile
from src.datasets.sources.places_lt import Archive

if TYPE_CHECKING:
    from PIL.Image import Image

TRAIN: dict[str, tuple[str, int] | None] = {  # archive member -> (list path, label); None marks an image outside the lists
    "data_256/a/airfield/00000001.jpg": ("train/airfield/00000001.jpg", 0),
    "data_256/a/airfield/00000002.jpg": ("train/airfield/00000002.jpg", 0),
    "data_256/a/airfield/00000003.jpg": None,
    "data_256/a/apartment_building/outdoor/00000001.jpg": ("train/apartment_building-outdoor/00000001.jpg", 1),
    "data_256/b/badlands/00000007.jpg": ("train/badlands/00000007.jpg", 2),
    "data_256/b/badlands/00000008.jpg": None,
}
VAL: dict[str, tuple[str, int] | None] = {
    "val_256/Places365_val_00000002.jpg": ("val/badlands/Places365_val_00000002.jpg", 2),
    "val_256/Places365_val_00000001.jpg": ("val/airfield/Places365_val_00000001.jpg", 0),
    "val_256/Places365_val_00000003.jpg": None,
    "val_256/Places365_val_00000004.jpg": ("val/apartment_building-outdoor/Places365_val_00000004.jpg", 1),
}


def jpeg(shade: int) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (shade, 0, 0)).save(buffer, format="JPEG")
    return buffer.getvalue()


def build_archive(members: dict[str, tuple[str, int] | None], broken: str | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for shade, name in enumerate(members):
            payload = b"not an image" if name == broken else jpeg(10 * shade + 5)
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def red(images: "Sequence[Image]") -> FloatArray:
    """A fake embedding: the red level and two constants."""
    return np.array([[image.getpixel((4, 4))[0], 1.0, 1.0] for image in images], dtype=np.float32)  # type: ignore[index]


class Archives:
    """Fake archives served from memory, with parts that fail on demand."""

    def __init__(self, broken: str | None = None) -> None:
        self.data = {"train": build_archive(TRAIN, broken), "val": build_archive(VAL)}
        self.archives = (Archive("val", "val", len(self.data["val"]), "test"),
                         Archive("train", "train", len(self.data["train"]), "train"))
        self.failures_left = 0

    def open_range(self, archive: Archive, start: int) -> BinaryIO:
        if self.failures_left:
            self.failures_left -= 1
            raise ConnectionError("simulated failure")
        stream = io.BytesIO(self.data[archive.name])
        stream.seek(start)
        return stream


def lists() -> dict[str, list[tuple[str, int]]]:
    return {"train": [entry for entry in TRAIN.values() if entry is not None],
            "test": [entry for entry in VAL.values() if entry is not None]}


def install(monkeypatch: pytest.MonkeyPatch, archives: Archives) -> None:
    monkeypatch.setattr(places_lt, "ARCHIVES", archives.archives)


def test_keys_match_archive_members_with_list_entries() -> None:
    train = Archive("train", "", 0, "train")
    val = Archive("val", "", 0, "test")
    for member, entry in TRAIN.items():
        if entry is not None:
            assert train.member_key(member) == train.list_key(entry[0])
    for member, entry in VAL.items():
        if entry is not None:
            assert val.member_key(member) == val.list_key(entry[0])


@pytest.mark.parametrize("chunk_size", [512, 1536, 1 << 20])
def test_extraction_embeds_each_listed_image_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  chunk_size: int) -> None:
    archives = Archives()
    install(monkeypatch, archives)
    chunks = places_lt.split_into_chunks(archives.archives, chunk_size)
    places_lt.extract(tmp_path, chunks, places_lt.listed_images(lists()), archives.open_range, red, 3)
    assert len(list(tmp_path.glob("*.npz"))) == len(chunks)
    assembled = places_lt.join_parts(lists(), tmp_path)
    assert assembled.labels.tolist() == [0, 0, 1, 2, 0, 1, 2]
    assert assembled.is_query.tolist() == [False] * 4 + [True] * 3
    assert assembled.details["missing_images"] == {"train": 0, "test": 0}
    np.testing.assert_allclose(np.linalg.norm(assembled.vectors, axis=1), 1.0, rtol=1e-6)


def test_failed_parts_are_retried_by_the_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archives = Archives()
    install(monkeypatch, archives)
    chunks = places_lt.split_into_chunks(archives.archives, 1024)
    archives.failures_left = 1
    targets = places_lt.listed_images(lists())
    with pytest.raises(RuntimeError, match="1 of 20 parts failed"):
        places_lt.extract(tmp_path, chunks, targets, archives.open_range, red, 1)
    missing = [chunk for chunk in chunks if not (tmp_path / chunk.file_name).exists()]
    assert len(missing) == 1
    places_lt.extract(tmp_path, missing, targets, archives.open_range, red, 2)
    assert places_lt.join_parts(lists(), tmp_path).details["missing_images"] == {"train": 0, "test": 0}


def test_too_many_missing_images_stop_the_assembly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archives = Archives(broken="data_256/b/badlands/00000007.jpg")
    install(monkeypatch, archives)
    chunks = places_lt.split_into_chunks(archives.archives, 1 << 20)
    places_lt.extract(tmp_path, chunks, places_lt.listed_images(lists()), archives.open_range, red, 1)
    with pytest.raises(RuntimeError, match="1 of 4 train images are missing"):
        places_lt.join_parts(lists(), tmp_path)
    monkeypatch.setattr(places_lt, "MAX_MISSING_FRACTION", 0.25)
    assembled = places_lt.join_parts(lists(), tmp_path)
    assert assembled.details["undecodable_images"] == 1 and len(assembled.labels) == 6


def test_preparation_downloads_nothing_already_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archives = Archives()
    install(monkeypatch, archives)
    raw = tmp_path / "raw" / "places_lt"
    raw.mkdir(parents=True)
    digests: dict[str, str] = {}
    for split, entries in lists().items():
        content = "".join(f"{path} {label}\n" for path, label in entries).encode()
        (raw / f"Places_LT_{split}.txt").write_bytes(content)
        digests[split] = hashlib.sha256(content).hexdigest()

    class FakeEmbedder:
        device = "cpu"
        embed_photos = staticmethod(red)

    opened: list[tuple[str, int]] = []

    def open_range(archive: Archive, start: int) -> BinaryIO:
        opened.append((archive.name, start))
        return archives.open_range(archive, start)

    monkeypatch.setattr(places_lt, "LIST_SHA256", digests)
    monkeypatch.setattr(places_lt, "CHUNK_SIZE", 2048)
    monkeypatch.setattr(places_lt, "ImageEmbedder", FakeEmbedder)
    monkeypatch.setattr(places_lt, "_open_remote_range", open_range)
    def fetch_info(url: str) -> RemoteFile:
        return RemoteFile(len(archives.data[url]), True)

    monkeypatch.setattr(places_lt, "fetch_info", fetch_info)

    assert prepare(("places_lt",), tmp_path, force=False) == []
    dataset = source("places_lt").load(tmp_path, np.random.default_rng(0))
    assert len(dataset) == 7 and int(dataset.is_query.sum()) == 3
    assert len(opened) == len(places_lt.split_into_chunks(archives.archives, 2048))
    opened.clear()
    assert prepare(("places_lt",), tmp_path, force=True) == []
    assert opened == []
    monkeypatch.setattr(places_lt, "CHUNK_SIZE", 4096)
    assert prepare(("places_lt",), tmp_path, force=True) == ["places_lt"]
