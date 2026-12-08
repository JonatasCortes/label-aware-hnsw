"""DINOv2-small image embeddings, the representation of every image dataset.

The image model and its libraries are heavy and needed only while preparing
data, so they are imported when an ``ImageEmbedder`` is created, never when
this module is imported. ``run.py`` and ``plot.py`` work without them.

The embedding of an image is the pooled output of the model (its normalised
class token), 384 numbers. Sources store it scaled to unit length with
``unit_length``.
"""

# The model libraries are only partly typed; the checks below are relaxed for
# this module, which is the only boundary with them.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy import float32
from numpy.typing import NDArray

from src.core.types import FloatArray

if TYPE_CHECKING:
    from PIL.Image import Image

MODEL_NAME = "facebook/dinov2-small"
IMAGE_SIZE = 224
PHOTO_RESIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageEmbedder:
    """Runs DINOv2-small on batches of images, on the fastest device available.

    Parameters
    ----------
    model_name : str, default MODEL_NAME
        Model name on the Hugging Face Hub.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        # Lets PyTorch run on the CPU the few operations the Apple GPU lacks.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from torchvision import transforms
        from transformers import AutoModel

        self.__torch: Any = torch
        if torch.backends.mps.is_available():
            self.__device: Any = torch.device("mps")
        elif torch.cuda.is_available():
            self.__device = torch.device("cuda")
        else:
            self.__device = torch.device("cpu")
        self.__model: Any = AutoModel.from_pretrained(model_name).to(self.__device).eval()
        self.__photo_preprocess: Any = transforms.Compose([
            transforms.Resize(PHOTO_RESIZE, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.model_name = model_name

    @property
    def device(self) -> str:
        """Return the name of the device the model runs on."""
        return str(self.__device)

    def embed_photos(self, images: "Sequence[Image]") -> FloatArray:
        """Embed photographs of any size.

        Each image is resized so its shorter side has 256 pixels, cropped to
        the central 224 x 224 square and normalised with the ImageNet
        statistics.

        Parameters
        ----------
        images : Sequence[PIL.Image.Image]
            RGB images.

        Returns
        -------
        FloatArray
            Matrix of shape ``(len(images), 384)``.
        """
        torch = self.__torch
        batch = torch.stack([self.__photo_preprocess(image) for image in images])
        return self.__pooled(batch.to(self.__device))

    def embed_small_images(self, images: NDArray[np.uint8], batch_size: int) -> FloatArray:
        """Embed small square images, enlarging them to the model's input size.

        Each image is enlarged to 224 x 224 by bicubic interpolation and
        normalised with the ImageNet statistics.

        Parameters
        ----------
        images : NDArray[np.uint8]
            Array of shape ``(n, height, width, 3)``.
        batch_size : int
            Images processed at once.

        Returns
        -------
        FloatArray
            Matrix of shape ``(n, 384)``.
        """
        torch = self.__torch
        mean = torch.tensor(IMAGENET_MEAN, device=self.__device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.__device).view(1, 3, 1, 1)
        parts: list[FloatArray] = []
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(images[start:start + batch_size]))
            batch = batch.to(self.__device).permute(0, 3, 1, 2).float() / 255.0
            batch = torch.nn.functional.interpolate(
                batch, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bicubic", align_corners=False)
            parts.append(self.__pooled((batch.clamp(0.0, 1.0) - mean) / std))
        return np.concatenate(parts)

    def __pooled(self, batch: Any) -> FloatArray:
        with self.__torch.inference_mode():
            output = self.__model(pixel_values=batch).pooler_output
        pooled: FloatArray = output.float().cpu().numpy().astype(float32)
        return pooled


def unit_length(vectors: FloatArray) -> FloatArray:
    """Scale every row to unit Euclidean length.

    Parameters
    ----------
    vectors : FloatArray
        Matrix with no zero row.

    Returns
    -------
    FloatArray
        New float32 matrix whose rows have length 1.

    Raises
    ------
    ValueError
        When a row is zero or not finite.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError("embeddings must be finite and non-zero.")
    scaled: FloatArray = (vectors / norms).astype(float32)
    return scaled
