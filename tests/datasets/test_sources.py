"""Sources prepare, store and open datasets; incomplete preparations are never read."""

from pathlib import Path

import numpy as np
import pytest

from src.datasets import prepare, source, source_names
from src.datasets.sources import inaturalist
from src.datasets.store import MANIFEST_FILE, load_prepared, write_prepared


def write_fake_cifar_embeddings(data_dir: Path) -> None:
    raw = data_dir / "raw" / "cifar100"
    raw.mkdir(parents=True)
    generator = np.random.default_rng(0)
    for split, per_class in (("train", 5), ("test", 2)):
        labels = np.repeat(np.arange(4), per_class).astype(np.int64)
        np.savez(raw / f"embeddings_{split}.npz",
                 vectors=generator.normal(size=(len(labels), 6)).astype(np.float32), labels=labels)


def test_every_source_is_found() -> None:
    assert set(source_names()) == {"cifar100", "inaturalist", "places_lt", "synthetic"}


def test_cifar_is_prepared_from_stored_embeddings(tmp_path: Path) -> None:
    write_fake_cifar_embeddings(tmp_path)
    cifar = source("cifar100")
    assert not cifar.is_ready(tmp_path)
    assert prepare(("cifar100",), tmp_path, force=False) == []
    dataset = cifar.load(tmp_path, np.random.default_rng(0))
    assert len(dataset) == 28 and dataset.dimension == 6
    np.testing.assert_array_equal(dataset.is_query, np.arange(28) >= 20)
    np.testing.assert_allclose(np.linalg.norm(dataset.vectors, axis=1), 1.0, rtol=1e-6)
    assert "20 base, 8 queries, 4 classes" in cifar.status(tmp_path)
    with pytest.raises(ValueError):
        cifar.load(tmp_path, np.random.default_rng(0), spread=1.0)


def test_fingerprint_follows_the_content(tmp_path: Path) -> None:
    labels = np.arange(4, dtype=np.int64)
    is_query = np.array([False, False, True, True])
    write_prepared(tmp_path / "a", np.ones((4, 2), np.float32), labels, is_query, {})
    write_prepared(tmp_path / "b", np.ones((4, 2), np.float32), labels, is_query, {})
    write_prepared(tmp_path / "c", np.zeros((4, 2), np.float32), labels, is_query, {})
    a, b, c = (load_prepared(name, tmp_path / name).fingerprint for name in "abc")
    assert a == b != c


def test_dataset_without_manifest_is_not_read(tmp_path: Path) -> None:
    write_prepared(tmp_path / "d", np.ones((2, 2), np.float32), np.zeros(2, np.int64),
                   np.array([False, True]), {})
    (tmp_path / "d" / MANIFEST_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        load_prepared("d", tmp_path / "d")


def test_prepared_arrays_are_read_only(tmp_path: Path) -> None:
    write_fake_cifar_embeddings(tmp_path)
    prepare(("cifar100",), tmp_path, force=False)
    dataset = source("cifar100").load(tmp_path, np.random.default_rng(0))
    with pytest.raises(ValueError):
        dataset.labels[0] = 1
    with pytest.raises(ValueError):
        dataset.split().base_ids[0] = 1


def test_inaturalist_assembly_sorts_by_name_and_holds_out_queries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shards = tmp_path / "raw" / "inaturalist" / "shards"
    shards.mkdir(parents=True)
    names = [f"train_val2018/Group/{species}/{image}.jpg"
             for species, count in ((7, 2), (3, 5), (12, 4)) for image in range(count)]
    vectors = np.random.default_rng(1).normal(size=(len(names), 4)).astype(np.float32)
    order = np.random.default_rng(2).permutation(len(names))
    for index, part in enumerate(np.array_split(order, 2)):
        np.savez(shards / f"shard_{index:05d}.npz", vectors=vectors[part],
                 names=np.array(names)[part])
    np.savez(shards / "shard_00002.npz", vectors=vectors[:1] + 5, names=np.array(names[:1]))
    monkeypatch.setattr(inaturalist, "EXPECTED_IMAGES", len(names))

    prepare(("inaturalist",), tmp_path, force=False)
    dataset = source("inaturalist").load(tmp_path, np.random.default_rng(0))
    sorted_names = sorted(names)
    np.testing.assert_array_equal(dataset.labels, [int(name.split("/")[2]) for name in sorted_names])
    expected = vectors[[names.index(name) for name in sorted_names]]
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(dataset.vectors, expected, rtol=1e-6)
    queries = np.bincount(dataset.labels[dataset.is_query], minlength=13)
    assert (queries[3], queries[7], queries[12]) == (3, 1, 3)


def test_synthetic_draws_depend_only_on_the_stream() -> None:
    synthetic = source("synthetic")
    first = synthetic.load(Path(), np.random.default_rng(3), spread=2.0, classes=5)
    second = synthetic.load(Path(), np.random.default_rng(3), spread=2.0, classes=5)
    other = synthetic.load(Path(), np.random.default_rng(4), spread=2.0, classes=5)
    np.testing.assert_array_equal(first.vectors, second.vectors)
    assert not np.array_equal(first.vectors, other.vectors)
    assert first.vectors.shape == (3000, 32)
    assert np.bincount(first.labels[first.is_query]).tolist() == [100] * 5
    assert first.fingerprint == second.fingerprint != other.fingerprint
    with pytest.raises(ValueError):
        synthetic.load(Path(), np.random.default_rng(3), classes=5)
