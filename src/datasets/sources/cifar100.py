"""CIFAR-100: 100 object classes, 500 training and 100 test images each.

The official training split is the base split and the official test split is
the query split. The long tail of CIFAR-100-LT is not made here: it is the
``matched_long_tail`` transformation, applied per replicate.

Preparation downloads the images once into ``raw/`` (the layout of
``torchvision``), embeds each split and keeps the embeddings in
``raw/cifar100/embeddings_<split>.npz``, so preparing again does not embed
again.
"""

import logging
import os
from pathlib import Path

import numpy as np
from numpy import float32, int64

from src.core.types import FloatArray, Labels
from src.datasets.sources import Assembled, PreparedSource
from src.datasets.sources._embedding import MODEL_NAME, ImageEmbedder, unit_length

BATCH_SIZE = 128
_LOGGER = logging.getLogger(__name__)


class Cifar100(PreparedSource):
    """Source of the CIFAR-100 dataset (see the module description)."""

    name = "cifar100"
    description = "CIFAR-100, 100 classes, DINOv2-small, official train/test split"

    def assemble(self, data_dir: Path) -> Assembled:
        base_vectors, base_labels = self.__embeddings(data_dir, train=True)
        query_vectors, query_labels = self.__embeddings(data_dir, train=False)
        vectors = unit_length(np.concatenate([base_vectors, query_vectors]))
        labels: Labels = np.concatenate([base_labels, query_labels])
        is_query = np.arange(len(labels)) >= len(base_labels)
        return Assembled(vectors, labels, is_query, {"model": MODEL_NAME})

    def __embeddings(self, data_dir: Path, train: bool) -> tuple[FloatArray, Labels]:
        split = "train" if train else "test"
        path = self.raw_directory(data_dir) / f"embeddings_{split}.npz"
        if not path.exists():
            _embed_split(data_dir / "raw", path, train)
        with np.load(path) as stored:
            vectors: FloatArray = np.asarray(stored["vectors"], dtype=float32)
            labels: Labels = np.asarray(stored["labels"], dtype=int64)
        return vectors, labels


SOURCE = Cifar100()


def _embed_split(images_root: Path, path: Path, train: bool) -> None:
    """Download one split if needed, embed it and save the vectors and labels."""
    from torchvision.datasets import CIFAR100  # pyright: ignore[reportMissingTypeStubs]

    images = CIFAR100(root=str(images_root), train=train, download=True)
    embedder = ImageEmbedder()
    _LOGGER.info("embedding the %s split on %s", "train" if train else "test", embedder.device)
    vectors = embedder.embed_small_images(np.asarray(images.data, dtype=np.uint8), BATCH_SIZE)
    targets: list[int] = images.targets  # pyright: ignore[reportUnknownMemberType]  # untyped torchvision attribute
    labels: Labels = np.asarray(targets, dtype=int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, vectors=vectors, labels=labels)
    os.replace(temporary, path)
