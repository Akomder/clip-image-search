"""Flickr8k download, on-disk caching, metadata handling and dataset statistics.

The Hugging Face mirror ``jxie/flickr8k`` stores each image together with its
five human-written captions. We save every image to ``data/flickr8k/images/``
once and write a ``metadata.csv`` so later runs (and the app) never need to
download again.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import IO, Iterable, Optional, Union

import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm.auto import tqdm

from . import config

# Small English stop-word list, so "most frequent words" shows content words
# (dog, man, water...) rather than "a", "the", "is".
STOPWORDS: set[str] = {
    "a", "an", "the", "is", "are", "in", "on", "of", "and", "with", "to", "at",
    "his", "her", "their", "its", "it", "while", "into", "for", "by", "from",
    "as", "up", "down", "out", "over", "near", "next", "some", "one", "two",
    "has", "have", "who", "that", "this", "there", "through", "front", "other",
    "something", "another", "be", "being", "them", "they", "he", "she", "him",
}

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# Download and cache
# --------------------------------------------------------------------------- #
def validate_hf_dataset(dataset: "datasets.DatasetDict") -> None:  # noqa: F821
    """Check that the downloaded dataset has the splits and columns we expect.

    Args:
        dataset: The ``DatasetDict`` returned by ``datasets.load_dataset``.

    Raises:
        ValueError: If a split or a column is missing, with a message that says
            exactly what was expected and what was found.
    """
    found_splits = set(dataset.keys())
    missing_splits = set(config.EXPECTED_SPLITS) - found_splits
    if missing_splits:
        raise ValueError(
            f"Dataset '{config.HF_DATASET_ID}' has splits {sorted(found_splits)}, "
            f"but this project expects {sorted(config.EXPECTED_SPLITS)}. "
            f"Missing: {sorted(missing_splits)}. The Hub mirror may have changed."
        )
    expected_columns = ["image"] + config.CAPTION_COLUMNS
    for split in config.EXPECTED_SPLITS:
        columns = dataset[split].column_names
        missing_columns = [c for c in expected_columns if c not in columns]
        if missing_columns:
            raise ValueError(
                f"Split '{split}' of '{config.HF_DATASET_ID}' has columns {columns}, "
                f"but this project expects {expected_columns}. Missing: {missing_columns}."
            )
    for split, expected in config.EXPECTED_SPLITS.items():
        actual = len(dataset[split])
        if actual != expected:
            # Not fatal: the code works for any size, but the numbers in the
            # README and the report would no longer match.
            print(f"[warning] split '{split}' has {actual} rows, expected {expected}.")


def metadata_is_complete() -> bool:
    """Return True if metadata.csv exists and every image it lists is on disk."""
    if not config.METADATA_PATH.exists():
        return False
    df = pd.read_csv(config.METADATA_PATH)
    if len(df) == 0:
        return False
    return all((config.FLICKR_DIR / p).exists() for p in df["path"])


def prepare_flickr8k(force: bool = False) -> pd.DataFrame:
    """Download Flickr8k once, save the images as JPEG files and write metadata.csv.

    On later calls the function sees the complete cache and returns immediately.

    Args:
        force: Re-download and overwrite even if a complete cache exists.

    Returns:
        The metadata table (see :func:`load_metadata`).
    """
    config.ensure_dirs()
    if not force and metadata_is_complete():
        print(f"Flickr8k already cached in {config.FLICKR_DIR} - skipping download.")
        return load_metadata()

    # Imported here so the app can start without the `datasets` package when
    # the cache already exists.
    from datasets import load_dataset

    print(f"Downloading '{config.HF_DATASET_ID}' from the Hugging Face Hub (~1 GB, a few minutes on Colab)...")
    dataset = load_dataset(config.HF_DATASET_ID)
    validate_hf_dataset(dataset)

    rows: list[dict] = []
    for split in config.SPLIT_ORDER:
        for idx, example in enumerate(tqdm(dataset[split], desc=f"Saving {split} images")):
            image_id = f"{split}_{idx:05d}"
            rel_path = f"images/{image_id}.jpg"
            out_path = config.FLICKR_DIR / rel_path
            if force or not out_path.exists():
                image: Image.Image = example["image"]
                image.convert("RGB").save(out_path, format="JPEG", quality=95)
            row = {"image_id": image_id, "split": split, "path": rel_path}
            for col in config.CAPTION_COLUMNS:
                row[col] = str(example[col]).strip()
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(config.METADATA_PATH, index=False)
    print(f"Saved {len(df)} images and {config.METADATA_PATH.name}.")
    return load_metadata()


def load_metadata() -> pd.DataFrame:
    """Load metadata.csv and add an absolute path column.

    Returns:
        DataFrame with columns ``image_id, split, path, caption_0..caption_4,
        abs_path``. Row order is train, validation, test - the same order the
        cached embedding files use.

    Raises:
        FileNotFoundError: If the dataset has not been prepared yet.
    """
    if not config.METADATA_PATH.exists():
        raise FileNotFoundError(
            f"{config.METADATA_PATH} not found. Run notebook 01 or call "
            "src.data.prepare_flickr8k() first."
        )
    df = pd.read_csv(config.METADATA_PATH)
    df["abs_path"] = [str(config.FLICKR_DIR / p) for p in df["path"]]
    return df


def get_split(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Return the rows of one split with a fresh 0..N-1 index.

    Args:
        df: The full metadata table.
        split: ``"train"``, ``"validation"``, ``"test"`` or ``"all"``.

    Returns:
        The filtered metadata, in the original order.
    """
    if split == "all":
        return df.reset_index(drop=True)
    return df[df["split"] == split].reset_index(drop=True)


def captions_long_format(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten 5 caption columns into one row per caption.

    Caption ``j`` of image ``i`` ends up at row ``5 * i + j``, so for evaluation
    ``caption_to_image = row // 5``.

    Args:
        df: Metadata of one split (index 0..N-1).

    Returns:
        DataFrame with columns ``image_idx, caption_idx, caption``.
    """
    records = []
    for image_idx, row in enumerate(df.itertuples(index=False)):
        for caption_idx, col in enumerate(config.CAPTION_COLUMNS):
            records.append(
                {"image_idx": image_idx, "caption_idx": caption_idx, "caption": getattr(row, col)}
            )
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- #
# Safe image loading (used for user uploads)
# --------------------------------------------------------------------------- #
def safe_open_image(source: Union[str, Path, IO[bytes]]) -> Optional[Image.Image]:
    """Open an image and convert it to RGB, or return None if it is not an image.

    ``Image.verify()`` detects truncated/corrupt files; we then re-open the file
    because ``verify()`` leaves the image object unusable.

    Args:
        source: A file path or a binary file-like object.

    Returns:
        An RGB PIL image, or None for non-image / corrupt input.
    """
    try:
        if isinstance(source, (str, Path)):
            with Image.open(source) as probe:
                probe.verify()
            with Image.open(source) as img:
                return img.convert("RGB")
        data = source.read()
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None


def extract_images_from_zip(zip_path: Union[str, Path], out_dir: Union[str, Path],
                            max_images: int) -> tuple[list[Path], list[str]]:
    """Extract the readable images of a .zip file into ``out_dir``.

    Entries are read into memory and re-saved under a generated name, so a
    malicious archive cannot write outside ``out_dir`` ("zip slip").

    Args:
        zip_path: Path of the uploaded archive.
        out_dir: Folder to write the extracted images to.
        max_images: Stop after this many images.

    Returns:
        (paths of saved images, names of skipped entries).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    skipped: list[str] = []
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        return [], [Path(zip_path).name + " (not a valid zip file)"]
    with archive:
        for info in archive.infolist():
            if info.is_dir() or "__MACOSX" in info.filename or Path(info.filename).name.startswith("."):
                continue
            if len(saved) >= max_images:
                skipped.append(f"{info.filename} (limit of {max_images} images reached)")
                continue
            with archive.open(info) as fh:
                image = safe_open_image(fh)
            if image is None:
                skipped.append(info.filename)
                continue
            out_path = out_dir / f"zip_{len(saved):04d}.jpg"
            image.save(out_path, format="JPEG", quality=95)
            saved.append(out_path)
    return saved, skipped


# --------------------------------------------------------------------------- #
# Dataset description
# --------------------------------------------------------------------------- #
def tokenize_caption(caption: str) -> list[str]:
    """Lower-case a caption and split it into alphabetic words.

    Args:
        caption: A raw caption string.

    Returns:
        List of words (punctuation removed).
    """
    return re.findall(r"[a-z]+", caption.lower())


def all_captions(df: pd.DataFrame) -> list[str]:
    """Return every caption of the table as one flat list."""
    return [c for col in config.CAPTION_COLUMNS for c in df[col].astype(str)]


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count images and captions per split.

    Args:
        df: Full metadata table.

    Returns:
        DataFrame indexed by split with ``images``, ``captions`` and
        ``captions_per_image`` columns, plus a ``total`` row.
    """
    summary = df.groupby("split", sort=False).size().rename("images").to_frame()
    summary = summary.reindex([s for s in config.SPLIT_ORDER if s in summary.index])
    summary["captions"] = summary["images"] * config.CAPTIONS_PER_IMAGE
    summary.loc["total"] = summary.sum()
    summary["captions_per_image"] = summary["captions"] // summary["images"]
    return summary


def caption_lengths(df: pd.DataFrame) -> pd.Series:
    """Return the length (in words) of every caption."""
    return pd.Series([len(tokenize_caption(c)) for c in all_captions(df)], name="words")


def top_words(df: pd.DataFrame, n: int = 25, remove_stopwords: bool = True) -> pd.DataFrame:
    """Most frequent words across all captions.

    Args:
        df: Metadata table.
        n: How many words to return.
        remove_stopwords: Drop function words such as "a" or "the".

    Returns:
        DataFrame with columns ``word, count`` sorted by count.
    """
    counter: Counter[str] = Counter()
    for caption in all_captions(df):
        words: Iterable[str] = tokenize_caption(caption)
        if remove_stopwords:
            words = [w for w in words if w not in STOPWORDS]
        counter.update(words)
    return pd.DataFrame(counter.most_common(n), columns=["word", "count"])


def vocabulary_size(df: pd.DataFrame) -> int:
    """Number of distinct words used in all captions."""
    vocab: set[str] = set()
    for caption in all_captions(df):
        vocab.update(tokenize_caption(caption))
    return len(vocab)
