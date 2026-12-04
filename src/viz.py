"""All plotting code. Every function returns a matplotlib Figure; notebooks call
:func:`save_figure` to write it to ``outputs/figures/`` at >= 150 dpi.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from . import config


def wrap(text: str, width: int = 32) -> str:
    """Wrap a long caption over several lines for figure titles."""
    return textwrap.fill(str(text), width=width)


def save_figure(fig: Figure, name: str, dpi: int = config.FIG_DPI) -> Path:
    """Save a figure to ``outputs/figures/{name}.png``.

    Args:
        fig: The figure to save.
        name: File name without extension.
        dpi: Resolution (the project requires at least 150).

    Returns:
        The written path.
    """
    config.ensure_dirs()
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=max(dpi, 150), bbox_inches="tight")
    return path


def _show_image(ax: plt.Axes, path_or_image, title: str = "", color: str = "black") -> None:
    """Draw an image on an axis without ticks, with an optional coloured frame."""
    image = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image).convert("RGB")
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(3 if color != "black" else 0.5)
    ax.set_title(title, fontsize=8, color=color)


def _layout_with_suptitle(fig: Figure, title_space_inches: float = 0.6) -> None:
    """tight_layout that keeps a fixed strip at the top free for the suptitle.

    Plain ``tight_layout`` ignores the suptitle, so on tall figures it would
    overlap the first row of images.
    """
    top = 1 - title_space_inches / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top))


# --------------------------------------------------------------------------- #
# Dataset description
# --------------------------------------------------------------------------- #
def plot_split_counts(summary: pd.DataFrame) -> Figure:
    """Bar chart of the number of images per split.

    Args:
        summary: Output of :func:`src.data.split_summary`.
    """
    data = summary.drop(index="total", errors="ignore")
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(data.index, data["images"], color=["#4C72B0", "#DD8452", "#55A868"][: len(data)])
    ax.bar_label(bars, labels=[f"{n} images\n{c} captions" for n, c in zip(data["images"], data["captions"])],
                 fontsize=8)
    ax.set_ylabel("Number of images")
    ax.set_title("Flickr8k: images per split (5 captions per image)")
    ax.set_ylim(0, data["images"].max() * 1.25)
    fig.tight_layout()
    return fig


def plot_caption_length_hist(lengths: pd.Series) -> Figure:
    """Histogram of caption lengths in words, with mean/median marked.

    Args:
        lengths: Output of :func:`src.data.caption_lengths`.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=range(0, int(lengths.max()) + 2), color="#4C72B0", edgecolor="white")
    ax.axvline(lengths.mean(), color="red", linestyle="--", label=f"mean = {lengths.mean():.1f}")
    ax.axvline(lengths.median(), color="black", linestyle=":", label=f"median = {lengths.median():.0f}")
    ax.set_xlabel("Caption length (words)")
    ax.set_ylabel("Number of captions")
    ax.set_title("Flickr8k caption length distribution (all 40,000 captions)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_top_words(words: pd.DataFrame) -> Figure:
    """Horizontal bar chart of the most frequent content words.

    Args:
        words: Output of :func:`src.data.top_words`.
    """
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(words) + 1.2))
    ax.barh(words["word"][::-1], words["count"][::-1], color="#55A868")
    ax.set_xlabel("Occurrences in captions")
    ax.set_title(f"Top {len(words)} most frequent words (stop words removed)")
    fig.tight_layout()
    return fig


def plot_sample_grid(df: pd.DataFrame, n: int = 8, seed: int = config.SEED, cols: int = 4) -> Figure:
    """Grid of random images, each with its five captions underneath.

    Args:
        df: Metadata table.
        n: Number of images.
        seed: Random seed for the sample.
        cols: Images per row.
    """
    sample = df.sample(n=n, random_state=seed)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 5.6 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (_, row) in zip(np.ravel(axes), sample.iterrows()):
        ax.axis("on")
        _show_image(ax, row["abs_path"], title=f"{row['image_id']}")
        captions = "\n".join(f"{i + 1}. {wrap(row[c], 45)}" for i, c in enumerate(config.CAPTION_COLUMNS))
        ax.set_xlabel(captions, fontsize=6.5, loc="left")
    fig.suptitle("Flickr8k samples with their 5 ground-truth captions", fontsize=13)
    _layout_with_suptitle(fig)
    return fig


# --------------------------------------------------------------------------- #
# Retrieval results
# --------------------------------------------------------------------------- #
def plot_query_results(query: str, paths: Sequence[str], scores: Sequence[float],
                       captions: Optional[Sequence[str]] = None, title: Optional[str] = None,
                       highlight: Optional[Sequence[bool]] = None) -> Figure:
    """Show the top-K images for one query, with cosine scores.

    Args:
        query: The text query (or a description of the query image).
        paths: Retrieved image paths, best first.
        scores: Their cosine similarities.
        captions: Optional ground-truth caption per image.
        title: Optional figure title (defaults to the query).
        highlight: Optional flags; True draws a green frame (e.g. correct image).
    """
    k = len(paths)
    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 4.2))
    axes = np.atleast_1d(axes)
    for i, (ax, path, score) in enumerate(zip(axes, paths, scores)):
        color = "green" if highlight is not None and highlight[i] else "black"
        _show_image(ax, path, title=f"#{i + 1}  cos = {score:.3f}", color=color)
        if captions is not None:
            ax.set_xlabel(wrap(captions[i], 34), fontsize=7)
    fig.suptitle(title or f'Query: "{query}"', fontsize=12)
    _layout_with_suptitle(fig)
    return fig


def plot_failure_cases(failures: Sequence[dict]) -> Figure:
    """One row per failed query: top-3 retrieved images + the correct image.

    Args:
        failures: Dicts from :func:`src.evaluate.find_failures` with keys
            ``query, rank, top_paths, top_scores, correct_path, correct_score``.
    """
    n = len(failures)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.4 * n))
    axes = np.atleast_2d(axes)
    for r, case in enumerate(failures):
        for c in range(3):
            _show_image(axes[r, c], case["top_paths"][c], title=f"retrieved #{c + 1}  cos={case['top_scores'][c]:.3f}",
                        color="red")
        _show_image(axes[r, 3], case["correct_path"],
                    title=f"CORRECT (rank {case['rank']})  cos={case['correct_score']:.3f}", color="green")
        axes[r, 0].set_ylabel(wrap(case["query"], 28), fontsize=8, rotation=0, ha="right", va="center", labelpad=10)
    fig.suptitle("Failure cases (ViT-B/32): correct image not in the top 5", fontsize=14)
    _layout_with_suptitle(fig)
    return fig


# --------------------------------------------------------------------------- #
# Model internals
# --------------------------------------------------------------------------- #
def plot_similarity_matrix(matrix: np.ndarray, row_labels: Sequence[str], col_labels: Sequence[str],
                           title: str, value_fmt: str = "{:.2f}") -> Figure:
    """Heatmap of an image x caption similarity matrix with values written in.

    Args:
        matrix: (N, M) values.
        row_labels: Labels for rows (images).
        col_labels: Labels for columns (captions).
        title: Figure title.
        value_fmt: Format string for the cell text.
    """
    fig, ax = plt.subplots(figsize=(1.1 * matrix.shape[1] + 3, 0.9 * matrix.shape[0] + 2.5))
    im = ax.imshow(matrix, cmap="viridis")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels([wrap(l, 22) for l in col_labels], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    threshold = matrix.min() + 0.6 * (matrix.max() - matrix.min())
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, value_fmt.format(matrix[i, j]), ha="center", va="center", fontsize=7,
                    color="black" if matrix[i, j] > threshold else "white")
    ax.set_xlabel("captions")
    ax.set_ylabel("images")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_attention_overlays(images: Sequence[np.ndarray], attention_maps: Sequence[np.ndarray],
                            titles: Sequence[str]) -> Figure:
    """Show each image next to its [CLS]-to-patch attention heat map overlay.

    Args:
        images: (H, W, 3) float arrays in [0, 1] (the crop the model saw).
        attention_maps: (H, W) arrays (already upsampled to image size).
        titles: One caption per image.
    """
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(3.3 * n, 7))
    axes = np.array(axes).reshape(2, n)
    for i in range(n):
        axes[0, i].imshow(images[i])
        axes[0, i].set_title(wrap(titles[i], 30), fontsize=8)
        axes[1, i].imshow(images[i])
        axes[1, i].imshow(attention_maps[i], cmap="jet", alpha=0.5)
        for ax in axes[:, i]:
            ax.axis("off")
    fig.suptitle("Where does the [CLS] token look? Top: model input. Bottom: [CLS]->patch attention\n"
                 "(ViT-B/32, last vision layer, mean of 12 heads; red = high)", fontsize=12)
    _layout_with_suptitle(fig, title_space_inches=0.8)
    return fig


def plot_tsne(image_xy: np.ndarray, text_xy: np.ndarray, n_lines: int = 40) -> Figure:
    """Scatter plot of 2-D t-SNE coordinates for images and texts.

    Args:
        image_xy: (N, 2) coordinates of image embeddings.
        text_xy: (N, 2) coordinates of the matching caption embeddings (same order).
        n_lines: Number of matched pairs to connect with a grey line.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    for i in range(min(n_lines, len(image_xy))):
        ax.plot([image_xy[i, 0], text_xy[i, 0]], [image_xy[i, 1], text_xy[i, 1]], color="grey",
                linewidth=0.5, alpha=0.6)
    ax.scatter(image_xy[:, 0], image_xy[:, 1], s=14, c="#4C72B0", label="image embeddings")
    ax.scatter(text_xy[:, 0], text_xy[:, 1], s=14, c="#DD8452", marker="^", label="text embeddings")
    ax.set_title(f"t-SNE of {len(image_xy)} test image-caption pairs (CLIP ViT-B/32)\n"
                 f"grey lines connect {min(n_lines, len(image_xy))} matched pairs")
    ax.legend()
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def plot_caption_probabilities(captions: Sequence[str], probabilities: np.ndarray,
                               cosines: np.ndarray, logit_scale: float) -> Figure:
    """Bar chart of softmax probabilities for candidate captions of one image.

    Args:
        captions: Candidate captions.
        probabilities: softmax(logit_scale * cosine) per caption.
        cosines: Raw cosine similarities per caption.
        logit_scale: exp(logit_scale) used for the softmax.
    """
    order = np.argsort(probabilities)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(captions) + 1.5))
    bars = ax.barh([wrap(captions[i], 50) for i in order], probabilities[order], color="#4C72B0")
    ax.bar_label(bars, labels=[f"p={probabilities[i]:.3f}  (cos={cosines[i]:.3f})" for i in order], fontsize=8,
                 padding=3)
    ax.set_xlim(0, 1.6)  # leave room for the text labels to the right of the longest bar
    ax.set_xlabel("softmax probability")
    ax.set_title(f"CLIP caption probabilities: softmax({logit_scale:.1f} x cosine)")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Evaluation charts
# --------------------------------------------------------------------------- #
def plot_metrics_bar(results: pd.DataFrame, metric_columns: Sequence[str], title: str) -> Figure:
    """Grouped bar chart: one group per metric, one bar per model/setting.

    Args:
        results: DataFrame with a ``model`` column and one column per metric (in %).
        metric_columns: Columns to plot.
        title: Figure title.
    """
    n_models = len(results)
    x = np.arange(len(metric_columns))
    width = 0.8 / max(n_models, 1)
    fig, ax = plt.subplots(figsize=(1.4 * len(metric_columns) + 3, 4.8))
    for i, (_, row) in enumerate(results.iterrows()):
        values = [row[m] for m in metric_columns]
        bars = ax.bar(x + (i - (n_models - 1) / 2) * width, values, width, label=row["model"])
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_columns)
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig
