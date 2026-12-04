"""Embedding cache and brute-force cosine-similarity search.

Because all embeddings are L2-normalized, the similarity between a query
vector ``q`` (shape D) and every indexed image (matrix ``E``, shape N x D) is
just ``E @ q``: one matrix-vector product. For 8000 images and D = 512 or 768
this takes well under a millisecond, so we do not need an approximate
nearest-neighbour library such as FAISS.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import config
from .data import get_split
from .encoder import ClipEncoder


# --------------------------------------------------------------------------- #
# Cache paths
# --------------------------------------------------------------------------- #
def embeddings_path(model_id: str, name: str) -> Path:
    """Path of a cached embedding matrix.

    Args:
        model_id: Hub id of the CLIP model.
        name: A split name (``train``/``validation``/``test``) or a custom tag
            such as ``test_captions``.

    Returns:
        ``outputs/embeddings/{model_short_name}_{name}.npy``
    """
    return config.EMBEDDINGS_DIR / f"{config.model_short_name(model_id)}_{name}.npy"


def index_exists(model_id: str, splits: Optional[list[str]] = None) -> bool:
    """True if image embeddings for all given splits are cached for this model."""
    splits = splits or config.SPLIT_ORDER
    return all(embeddings_path(model_id, s).exists() for s in splits)


def load_cached(path: Path, expected_rows: int) -> Optional[np.ndarray]:
    """Load a cached .npy file if it exists and has the expected number of rows.

    Args:
        path: The .npy file.
        expected_rows: Number of rows the matrix must have (guards against a
            stale cache built from a different dataset version).

    Returns:
        The float32 array, or None if missing or stale.
    """
    if not path.exists():
        return None
    array = np.load(path)
    if array.shape[0] != expected_rows:
        print(f"[cache] {path.name} has {array.shape[0]} rows, expected {expected_rows}: rebuilding.")
        return None
    return array.astype(np.float32)


# --------------------------------------------------------------------------- #
# Building / loading embeddings
# --------------------------------------------------------------------------- #
def build_or_load_split_embeddings(encoder: Optional[ClipEncoder], model_id: str, df: pd.DataFrame,
                                   split: str, batch_size: int = config.DEFAULT_BATCH_SIZE,
                                   force: bool = False) -> tuple[np.ndarray, Optional[float]]:
    """Return image embeddings of one split, encoding only if not cached.

    Args:
        encoder: A loaded encoder for ``model_id`` (may be None if you are sure
            the cache exists; it is required when encoding is needed).
        model_id: Hub id, used for the cache file name.
        df: Full metadata table.
        split: ``"train"``, ``"validation"`` or ``"test"``.
        batch_size: Encoding batch size.
        force: Ignore the cache and re-encode.

    Returns:
        (embeddings of shape (N_split, D), seconds spent encoding or None if
        loaded from cache).
    """
    split_df = get_split(df, split)
    path = embeddings_path(model_id, split)
    if not force:
        cached = load_cached(path, len(split_df))
        if cached is not None:
            return cached, None
    if encoder is None:
        raise ValueError(f"No cache at {path} and no encoder given to build it.")
    config.ensure_dirs()
    start = time.perf_counter()
    embeddings = encoder.encode_image_paths(split_df["abs_path"].tolist(), batch_size=batch_size)
    seconds = time.perf_counter() - start
    np.save(path, embeddings)
    print(f"[cache] saved {path.name}  shape={embeddings.shape}  ({seconds:.1f} s)")
    return embeddings, seconds


def build_or_load_full_index(encoder: Optional[ClipEncoder], model_id: str, df: pd.DataFrame,
                             batch_size: int = config.DEFAULT_BATCH_SIZE,
                             force: bool = False) -> np.ndarray:
    """Return embeddings for all 8000 images (train + validation + test, in metadata order).

    Each split is cached in its own file so evaluation can reuse the test part.

    Args:
        encoder: Loaded encoder (only needed if something must be encoded).
        model_id: Hub id.
        df: Full metadata table (rows ordered train, validation, test).
        batch_size: Encoding batch size.
        force: Ignore the cache and re-encode.

    Returns:
        (8000, D) float32 array aligned with ``df`` rows.
    """
    parts = [build_or_load_split_embeddings(encoder, model_id, df, s, batch_size, force)[0]
             for s in config.SPLIT_ORDER]
    full = np.concatenate(parts, axis=0)
    # Sanity check: the concatenation order must match the metadata row order.
    expected_order = pd.concat([get_split(df, s) for s in config.SPLIT_ORDER])["image_id"].tolist()
    if expected_order != df["image_id"].tolist():
        raise RuntimeError("metadata.csv is not ordered train/validation/test; re-run prepare_flickr8k(force=True).")
    return full


def build_or_load_text_embeddings(encoder: Optional[ClipEncoder], model_id: str, texts: list[str],
                                  tag: str, force: bool = False) -> np.ndarray:
    """Encode a list of texts once and cache the result under ``tag``.

    Args:
        encoder: Loaded encoder (only needed if not cached).
        model_id: Hub id.
        texts: The captions/queries to encode.
        tag: Cache name suffix, e.g. ``"test_captions"``.
        force: Ignore the cache.

    Returns:
        (len(texts), D) float32 array.
    """
    path = embeddings_path(model_id, tag)
    if not force:
        cached = load_cached(path, len(texts))
        if cached is not None:
            return cached
    if encoder is None:
        raise ValueError(f"No cache at {path} and no encoder given to build it.")
    config.ensure_dirs()
    embeddings = encoder.encode_texts(texts, show_progress=True)
    np.save(path, embeddings)
    print(f"[cache] saved {path.name}  shape={embeddings.shape}")
    return embeddings


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest scores, sorted from best to worst.

    ``argpartition`` finds the top-k in O(N) without sorting the whole array;
    then only those k are sorted.

    Args:
        scores: 1-D array of similarity scores.
        k: Number of results.

    Returns:
        1-D int array of length ``min(k, len(scores))``.
    """
    k = min(k, len(scores))
    if k <= 0:
        return np.zeros(0, dtype=int)
    candidates = np.argpartition(-scores, k - 1)[:k]
    return candidates[np.argsort(-scores[candidates])]


@dataclass
class ImageIndex:
    """An in-memory image collection: normalized embeddings + file paths (+ optional captions).

    Attributes:
        embeddings: (N, D) unit-length image embeddings.
        paths: N image file paths, aligned with ``embeddings``.
        captions: Optional N ground-truth captions (shown in the app).
    """

    embeddings: np.ndarray
    paths: list[str]
    captions: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        """Number of indexed images."""
        return len(self.paths)

    def search(self, query_embedding: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Find the ``k`` images most similar to a query embedding.

        Args:
            query_embedding: (D,) or (1, D) unit-length vector (text OR image -
                both live in the same space, so the same code serves both).
            k: Number of results.

        Returns:
            (indices, cosine scores), best first.
        """
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        scores = self.embeddings @ query  # cosine similarity, since both are unit length
        idx = top_k(scores, k)
        return idx, scores[idx]


def load_dataset_index(model_id: str, df: pd.DataFrame, encoder: Optional[ClipEncoder] = None,
                       batch_size: int = config.DEFAULT_BATCH_SIZE) -> ImageIndex:
    """Build an :class:`ImageIndex` over all Flickr8k images for one model.

    Loads cached embeddings; encodes (with ``encoder``) only what is missing.

    Args:
        model_id: Hub id.
        df: Full metadata table.
        encoder: Encoder used if the cache is missing.
        batch_size: Encoding batch size.

    Returns:
        The ready-to-search index.
    """
    embeddings = build_or_load_full_index(encoder, model_id, df, batch_size)
    return ImageIndex(embeddings=embeddings, paths=df["abs_path"].tolist(),
                      captions=df["caption_0"].astype(str).tolist())
