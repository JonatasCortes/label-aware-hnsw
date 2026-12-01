"""Joins the embedding shards of iNaturalist 2018 into base and query files.

The species id is the folder name inside the archive
(``train_val2018/<supercategory>/<species id>/<image>.jpg``), so no
annotation file is needed. Because the archive mixes the official train and
validation images, ``per_species`` images of each species are held out as
queries with a fixed seed. Run from the project root:

    python -m experiments.inaturalist.build_npz
"""

import argparse
from pathlib import Path

import numpy as np
from numpy import float32, int64, intp

from src.core.types import FloatArray, IndexArray, Labels

SPECIES_PART = 2


def read_shards(folder: Path) -> tuple[FloatArray, Labels]:
    """Load every shard, drop repeated image names and read the species."""
    vectors: list[FloatArray] = []
    names: list[str] = []
    for path in sorted(folder.glob("shard_*.npz")):
        with np.load(path) as shard:
            vectors.append(np.asarray(shard["vectors"], dtype=float32))
            names.extend(str(name) for name in shard["names"])
    if not vectors:
        raise SystemExit(f"no shards found in {folder}.")
    _, first = np.unique(np.array(names), return_index=True)
    keep: IndexArray = np.sort(first).astype(intp)
    labels: Labels = np.array([int(names[i].split("/")[SPECIES_PART])  # type: ignore
                               for i in keep], dtype=int64)
    return np.concatenate(vectors)[keep], labels


def hold_out(labels: Labels, per_species: int, seed: int) -> tuple[IndexArray, IndexArray]:
    """Pick the rows kept as queries: up to ``per_species`` of each species.

    A species always keeps at least one row in the base.
    """
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
    generator = np.random.default_rng(seed)
    base_parts: list[IndexArray] = []
    query_parts: list[IndexArray] = []
    for group in groups:
        shuffled = generator.permutation(group)
        count = min(per_species, len(group) - 1)
        query_parts.append(shuffled[:count])
        base_parts.append(shuffled[count:])
    return np.concatenate(base_parts), np.concatenate(query_parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path,
                        default=Path("data/inaturalist/shards"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--per-species", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    vectors, labels = read_shards(args.shards)
    print(f"{len(vectors)} images, {len(np.unique(labels))} species "
          "(the full archive has 461939 images and 8142 species)")
    base_ids, query_ids = hold_out(labels, args.per_species, args.seed)
    for name, ids in (("train", base_ids), ("val", query_ids)):
        path = args.out / f"inaturalist_{name}.npz"
        np.savez(path, vectors=vectors[ids], labels=labels[ids])
        print(f"saved {path}: {len(ids)} vectors")


if __name__ == "__main__":
    main()
