"""Extracts DINOv2-small embeddings of CIFAR-100 and saves them as .npz files.

Run from the project root, with the packages of requirements-embeddings.txt:

    python -m experiments.cifar100.extract

Writes ``data/cifar100_train.npz`` (50,000 vectors, 500 per class) and
``data/cifar100_test.npz`` (10,000 vectors, 100 per class). Each file has
``vectors`` (float32, one row per image) and ``labels`` (int64), the format
read by ``load_npz``. Images are not kept: only the vectors. Files that
already exist are skipped unless ``--force`` is given.
"""

from torchvision.datasets import CIFAR100  # type: ignore
import argparse
import os
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt

# Lets PyTorch run on the CPU the few operations the Apple GPU lacks. It must
# be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402
from transformers import AutoModel  # noqa: E402

MODEL_NAME = "facebook/dinov2-small"
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device() -> torch.device:
    """Return the fastest device available: Apple GPU, CUDA or CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def embed(model: torch.nn.Module, images: npt.NDArray[np.uint8], device: torch.device, batch_size: int) -> npt.NDArray[np.float32]:
    """Compute the DINOv2 embedding of every image.

    Each 32x32 image is enlarged to 224x224 with bicubic interpolation and
    normalized with the ImageNet statistics. The embedding is the pooled
    output of the model (the normalized class token), with 384 components.

    Parameters
    ----------
    model : torch.nn.Module
        DINOv2 model in evaluation mode, already on ``device``.
    images : npt.NDArray[np.uint8]
        Array of shape ``(n_images, 32, 32, 3)``.
    device : torch.device
        Device where the model runs.
    batch_size : int
        Number of images processed at once.

    Returns
    -------
    npt.NDArray[np.float32]
        Matrix of shape ``(n_images, 384)``.
    """
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    chunks: list[npt.NDArray[np.float32]] = []
    started = time.perf_counter()
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(  # type: ignore
            images[start:start + batch_size]).to(device)
        batch = batch.permute(0, 3, 1, 2).float() / 255.0
        batch = functional.interpolate(batch, size=(IMAGE_SIZE, IMAGE_SIZE),
                                       mode="bicubic", align_corners=False)
        batch = (batch.clamp(0.0, 1.0) - mean) / std
        with torch.inference_mode():
            pooled = model(pixel_values=batch).pooler_output
        chunks.append(pooled.float().cpu().numpy())
        done = start + len(batch)
        if (start // batch_size) % 20 == 0 or done == len(images):
            rate = done / (time.perf_counter() - started)
            print(
                f"  {done}/{len(images)} images ({rate:.0f} images/s)", flush=True)
    return np.concatenate(chunks).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}")
    model = AutoModel.from_pretrained(  # type: ignore
        MODEL_NAME).to(device).eval()
    args.data_dir.mkdir(parents=True, exist_ok=True)

    for is_train in (True, False):
        name = "train" if is_train else "test"
        target = args.data_dir / f"cifar100_{name}.npz"
        if target.exists() and not args.force:
            print(f"{target} already exists, skipping")
            continue
        print(f"embedding the {name} split")
        dataset = CIFAR100(root=str(args.data_dir / "raw"),
                           train=is_train, download=True)
        vectors = embed(model, np.asarray(  # type: ignore
            dataset.data, dtype=np.uint8), device, args.batch_size)
        labels = np.asarray(dataset.targets, dtype=np.int64)  # type: ignore
        if not np.isfinite(vectors).all():
            raise RuntimeError(
                "the embeddings contain NaN or infinite values.")
        np.savez(target, vectors=vectors, labels=labels)
        print(
            f"saved {target}: {vectors.shape}, {len(np.unique(labels))} classes")


if __name__ == "__main__":
    main()
