"""CLIP image/text encoders that return L2-normalized embeddings.

CLIP (Radford et al., 2021) has two towers trained jointly:

* a **vision encoder** (here a Vision Transformer) that turns an image into a
  vector, followed by a linear ``visual_projection`` into the shared space;
* a **text encoder** (a causal Transformer) that turns a caption into a vector,
  followed by a linear ``text_projection`` into the same shared space.

During training, matched image-caption pairs are pulled together and
mismatched pairs pushed apart using cosine similarity. That is why we always
L2-normalize the projected vectors: once every vector has length 1, the plain
dot product *is* the cosine similarity, and search becomes one matrix product.

We call the towers explicitly (``vision_model`` -> ``visual_projection``)
instead of the ``get_image_features`` shortcut, so every step can be pointed
to in the code and so it behaves the same across ``transformers`` versions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from packaging.version import Version
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import CLIPModel, CLIPProcessor

from . import config


class _ImagePathDataset(Dataset):
    """Loads and preprocesses images from disk, one per index.

    Used with a DataLoader so image decoding/resizing (CPU work) can overlap
    with the GPU forward pass when ``num_workers > 0``.
    """

    def __init__(self, paths: Sequence[Union[str, Path]], processor: CLIPProcessor) -> None:
        """Store the paths and the CLIP image processor.

        Args:
            paths: Image file paths.
            processor: The model's CLIPProcessor (we use its image part).
        """
        self.paths = [str(p) for p in paths]
        self.image_processor = processor.image_processor

    def __len__(self) -> int:
        """Number of images."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Return the preprocessed pixel tensor (3, H, W) of image ``idx``."""
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
        pixel_values = self.image_processor(images=rgb, return_tensors="pt")["pixel_values"]
        return pixel_values[0]


class ClipEncoder:
    """Wraps a Hugging Face CLIP model and exposes batched, normalized encoding.

    Example:
        >>> enc = ClipEncoder("openai/clip-vit-base-patch32")
        >>> img_emb = enc.encode_images([pil_image])         # (1, 512)
        >>> txt_emb = enc.encode_texts(["a dog on a beach"])  # (1, 512)
        >>> cosine = img_emb @ txt_emb.T
    """

    def __init__(
        self,
        model_id: str = config.MAIN_MODEL,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        attn_implementation: Optional[str] = None,
    ) -> None:
        """Download (or load from the HF cache) the model and its processor.

        Args:
            model_id: Hub id, e.g. ``"openai/clip-vit-base-patch32"``.
            device: Device to run on; defaults to CUDA if available.
            dtype: Override the precision (defaults to fp16 on CUDA, fp32 on CPU).
            attn_implementation: Pass ``"eager"`` to make the model able to
                return attention weights (needed for attention maps).
        """
        self.model_id = model_id
        self.device = device or config.get_device()
        self.dtype = dtype or config.get_dtype(self.device)
        # transformers >= 4.56 renamed `torch_dtype` to `dtype` (the old name still works but warns).
        dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
        kwargs: dict = {dtype_key: self.dtype}
        if attn_implementation is not None:
            kwargs["attn_implementation"] = attn_implementation
        self.model: CLIPModel = CLIPModel.from_pretrained(model_id, **kwargs).to(self.device)
        self.model.eval()  # inference mode: disables dropout
        self.processor: CLIPProcessor = CLIPProcessor.from_pretrained(model_id)
        self.embedding_dim: int = int(self.model.config.projection_dim)

    # ------------------------------------------------------------------ #
    @property
    def logit_scale(self) -> float:
        """CLIP's learned temperature, already exponentiated (about 100).

        CLIP learns ``log(1/tau)`` as a scalar parameter. Multiplying cosine
        similarities (range -1..1) by ``exp(logit_scale)`` stretches them to
        a range where softmax produces confident probabilities.
        """
        return float(self.model.logit_scale.exp().item())

    @property
    def short_name(self) -> str:
        """File-name-safe model name, e.g. ``clip-vit-base-patch32``."""
        return config.model_short_name(self.model_id)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _project_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Vision tower + projection + L2 normalization for a batch of pixels.

        Args:
            pixel_values: (B, 3, H, W) preprocessed images.

        Returns:
            (B, D) float32 tensor of unit-length image embeddings.
        """
        pixel_values = pixel_values.to(self.device, dtype=self.dtype)
        vision_out = self.model.vision_model(pixel_values=pixel_values)
        # pooler_output = post-LayerNorm hidden state of the [CLS] token, which
        # attends to all patches and so summarizes the whole image.
        pooled = vision_out.pooler_output
        projected = self.model.visual_projection(pooled)
        # Normalize in fp32 for numerical stability; unit length means
        # dot product == cosine similarity.
        return F.normalize(projected.float(), dim=-1)

    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image], batch_size: int = config.DEFAULT_BATCH_SIZE,
                      show_progress: bool = False) -> np.ndarray:
        """Encode in-memory PIL images.

        Args:
            images: RGB PIL images.
            batch_size: Images per forward pass.
            show_progress: Show a tqdm bar.

        Returns:
            (N, D) float32 array, each row L2-normalized.
        """
        if len(images) == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        chunks = []
        starts = range(0, len(images), batch_size)
        for start in tqdm(starts, desc="Encoding images", disable=not show_progress):
            batch = [img.convert("RGB") for img in images[start:start + batch_size]]
            pixel_values = self.processor.image_processor(images=batch, return_tensors="pt")["pixel_values"]
            chunks.append(self._project_pixels(pixel_values).cpu())
        return torch.cat(chunks).numpy()

    @torch.no_grad()
    def encode_image_paths(self, paths: Sequence[Union[str, Path]], batch_size: int = config.DEFAULT_BATCH_SIZE,
                           show_progress: bool = True, num_workers: Optional[int] = None) -> np.ndarray:
        """Encode images stored on disk (used to build the search index).

        Args:
            paths: Image file paths.
            batch_size: Images per forward pass.
            show_progress: Show a tqdm bar.
            num_workers: DataLoader worker processes; defaults to 2 on GPU
                (to keep the GPU fed) and 0 on CPU.

        Returns:
            (N, D) float32 array, each row L2-normalized, in the order of ``paths``.
        """
        if len(paths) == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        if num_workers is None:
            num_workers = 2 if self.device.type == "cuda" else 0
        loader = DataLoader(_ImagePathDataset(paths, self.processor), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
        chunks = []
        for pixel_values in tqdm(loader, desc=f"Encoding images ({self.short_name})", disable=not show_progress):
            chunks.append(self._project_pixels(pixel_values).cpu())
        return torch.cat(chunks).numpy()

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 256,
                     show_progress: bool = False) -> np.ndarray:
        """Encode captions or queries.

        Args:
            texts: Strings to encode. Longer than 77 tokens are truncated,
                because CLIP's positional embeddings only cover 77 positions.
            batch_size: Texts per forward pass.
            show_progress: Show a tqdm bar.

        Returns:
            (N, D) float32 array, each row L2-normalized.
        """
        if len(texts) == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        chunks = []
        starts = range(0, len(texts), batch_size)
        for start in tqdm(starts, desc="Encoding texts", disable=not show_progress):
            batch = list(texts[start:start + batch_size])
            tokens = self.processor.tokenizer(batch, padding=True, truncation=True,
                                              max_length=config.CLIP_CONTEXT_LENGTH, return_tensors="pt")
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            text_out = self.model.text_model(**tokens)
            # pooler_output = hidden state at the end-of-text token. The text
            # transformer uses a causal mask, so only the LAST token has seen
            # every word of the caption - it is the natural sentence summary.
            projected = self.model.text_projection(text_out.pooler_output)
            chunks.append(F.normalize(projected.float(), dim=-1).cpu())
        return torch.cat(chunks).numpy()


class MultilingualTextEncoder:
    """Multilingual text encoder aligned to CLIP ViT-B/32's embedding space.

    ``clip-ViT-B-32-multilingual-v1`` is a multilingual DistilBERT "student"
    trained by knowledge distillation (Reimers & Gurevych, 2020) to output the
    same vector as CLIP's English text encoder ("teacher") for a sentence and
    its translations. Its text vectors can therefore be compared with the
    *unchanged* CLIP ViT-B/32 image embeddings.
    """

    def __init__(self, model_id: str = config.MULTILINGUAL_TEXT_MODEL,
                 device: Optional[torch.device] = None) -> None:
        """Load the sentence-transformers model.

        Args:
            model_id: Hub id of the multilingual model.
            device: Device to run on; defaults to CUDA if available.

        Raises:
            ImportError: If ``sentence-transformers`` is not installed.
        """
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model_id = model_id
        self.device = device or config.get_device()
        self.model = SentenceTransformer(model_id, device=str(self.device))

    def encode_texts(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Encode texts in any supported language.

        Args:
            texts: Query strings.
            batch_size: Texts per forward pass.

        Returns:
            (N, 512) float32 array, each row L2-normalized.
        """
        embeddings = self.model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True,
                                       normalize_embeddings=True, show_progress_bar=False)
        return embeddings.astype(np.float32)
