"""Central configuration: paths, model names, dataset constants, device helpers.

Every other module imports its settings from here, so changing a path or a model
name in this one file changes it everywhere in the project.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# The project root is the folder that contains src/, app.py and README.md.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# DATA_DIR and OUTPUT_DIR can be redirected with environment variables, e.g. to
# Google Drive in Colab, so the downloaded images and cached embeddings survive
# a runtime reset. By default they live inside the project folder.
DATA_DIR: Path = Path(os.environ.get("CLIP_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_DIR: Path = Path(os.environ.get("CLIP_OUTPUT_DIR", PROJECT_ROOT / "outputs"))

FLICKR_DIR: Path = DATA_DIR / "flickr8k"
IMAGES_DIR: Path = FLICKR_DIR / "images"
METADATA_PATH: Path = FLICKR_DIR / "metadata.csv"

EMBEDDINGS_DIR: Path = OUTPUT_DIR / "embeddings"
FIGURES_DIR: Path = OUTPUT_DIR / "figures"
RESULTS_DIR: Path = OUTPUT_DIR / "results"

TEST_QUERIES_PATH: Path = PROJECT_ROOT / "test_queries.csv"

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
HF_DATASET_ID: str = "jxie/flickr8k"
EXPECTED_SPLITS: dict[str, int] = {"train": 6000, "validation": 1000, "test": 1000}
SPLIT_ORDER: list[str] = ["train", "validation", "test"]
CAPTION_COLUMNS: list[str] = [f"caption_{i}" for i in range(5)]
CAPTIONS_PER_IMAGE: int = len(CAPTION_COLUMNS)

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
MAIN_MODEL: str = "openai/clip-vit-base-patch32"
LARGE_MODEL: str = "openai/clip-vit-large-patch14"
ALL_MODELS: list[str] = [MAIN_MODEL, LARGE_MODEL]

# Multilingual text encoder distilled into the CLIP ViT-B/32 text space
# (Reimers & Gurevych, 2020). Only used by the optional Vietnamese tab.
MULTILINGUAL_TEXT_MODEL: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
# The multilingual student was trained to imitate the text tower of THIS model,
# so its text embeddings are only comparable with this model's image embeddings.
MULTILINGUAL_IMAGE_MODEL: str = MAIN_MODEL

# CLIP's text transformer has a fixed context of 77 tokens (incl. start/end).
CLIP_CONTEXT_LENGTH: int = 77

DEFAULT_BATCH_SIZE: int = 64
PROMPT_TEMPLATE: str = "a photo of {caption}"

# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
SEED: int = 42
FIG_DPI: int = 150

# Vietnamese / English query pairs used to verify that the multilingual text
# encoder really lands in the same embedding space as CLIP ViT-B/32.
VI_EN_CHECK_PAIRS: list[tuple[str, str]] = [
    ("một con chó đang chạy trên bãi biển", "a dog running on the beach"),
    ("một người đàn ông đang đạp xe", "a man riding a bicycle"),
    ("trẻ em đang chơi trong công viên", "children playing in a park"),
    ("hai con chó đang chơi trên tuyết", "two dogs playing in the snow"),
    ("một người đang leo vách đá", "a person climbing a rock wall"),
]
# The Vietnamese feature is enabled only if, on average, at least this many of
# the top-5 images for the Vietnamese query also appear in the top-5 for its
# English translation (searched with CLIP's own text encoder).
VI_MIN_MEAN_OVERLAP: float = 1.0


def ensure_dirs() -> None:
    """Create every output/data folder the project writes to (no-op if present)."""
    for folder in (IMAGES_DIR, EMBEDDINGS_DIR, FIGURES_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch so sampling and t-SNE are reproducible.

    Args:
        seed: The integer seed to use everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the CUDA device if a GPU is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dtype(device: torch.device) -> torch.dtype:
    """Choose the numeric precision for a device.

    fp16 halves memory and roughly doubles throughput on a T4 GPU with no
    measurable loss in retrieval quality; most CPUs have no fast fp16 kernels,
    so we stay in fp32 there.

    Args:
        device: The device the model will run on.

    Returns:
        torch.float16 on CUDA, torch.float32 otherwise.
    """
    return torch.float16 if device.type == "cuda" else torch.float32


def model_short_name(model_id: str) -> str:
    """Turn a Hub id into a file-name-safe short name.

    Args:
        model_id: For example ``"openai/clip-vit-base-patch32"``.

    Returns:
        For example ``"clip-vit-base-patch32"``.
    """
    return model_id.split("/")[-1]


def model_display_name(model_id: str) -> str:
    """Human-readable label for a model, used in figures and the app.

    Args:
        model_id: A Hub model id.

    Returns:
        ``"ViT-B/32"`` or ``"ViT-L/14"`` for the two CLIP models, else the short name.
    """
    names = {MAIN_MODEL: "ViT-B/32", LARGE_MODEL: "ViT-L/14"}
    return names.get(model_id, model_short_name(model_id))
