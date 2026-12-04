"""Retrieval evaluation on the Flickr8k test split (1000 images, 5000 captions).

Metrics
-------
* **Text -> image Recall@K**: for every caption, rank the 1000 test images by
  cosine similarity; a hit if the caption's own image is among the top K.
* **Image -> text Recall@K**: for every image, rank the 5000 captions; a hit if
  at least one of its 5 captions is among the top K.
* **Median rank**: the median position of the correct item (1 = perfect).

Run from the command line (after notebook 01 or ``prepare_flickr8k()``)::

    python -m src.evaluate                 # both models
    python -m src.evaluate --models openai/clip-vit-base-patch32
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

from . import config
from .data import captions_long_format, get_split, prepare_flickr8k
from .encoder import ClipEncoder, MultilingualTextEncoder
from .index import (ImageIndex, build_or_load_split_embeddings, build_or_load_text_embeddings,
                    load_dataset_index)

KS: tuple[int, ...] = (1, 5, 10)
RELEVANT_COLUMN: str = "relevant (y/n)"


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def text_to_image_ranks(similarity: np.ndarray, caption_to_image: np.ndarray) -> np.ndarray:
    """1-based rank of the correct image for every caption.

    Args:
        similarity: (num_captions, num_images) cosine similarities.
        caption_to_image: (num_captions,) index of each caption's image.

    Returns:
        (num_captions,) int array; 1 means the correct image was ranked first.
    """
    correct_scores = similarity[np.arange(len(caption_to_image)), caption_to_image]
    # rank = 1 + number of images that score strictly higher than the correct one
    return (similarity > correct_scores[:, None]).sum(axis=1) + 1


def image_to_text_ranks(similarity: np.ndarray, caption_to_image: np.ndarray) -> np.ndarray:
    """1-based rank of the best-ranked correct caption for every image.

    Args:
        similarity: (num_captions, num_images) cosine similarities.
        caption_to_image: (num_captions,) index of each caption's image.

    Returns:
        (num_images,) int array.
    """
    sim_i2t = similarity.T  # (num_images, num_captions)
    num_images = sim_i2t.shape[0]
    ranks = np.empty(num_images, dtype=int)
    for i in range(num_images):
        own_captions = np.where(caption_to_image == i)[0]
        best_own_score = sim_i2t[i, own_captions].max()
        # The best of the 5 correct captions determines whether the image is a hit.
        ranks[i] = (sim_i2t[i] > best_own_score).sum() + 1
    return ranks


def recall_at_k(ranks: np.ndarray, ks: Sequence[int] = KS) -> dict[str, float]:
    """Recall@K in percent from an array of ranks.

    Args:
        ranks: 1-based ranks of the correct item.
        ks: Cut-offs.

    Returns:
        ``{"R@1": ..., "R@5": ..., "R@10": ..., "MedR": ...}``
    """
    metrics = {f"R@{k}": float((ranks <= k).mean() * 100) for k in ks}
    metrics["MedR"] = float(np.median(ranks))
    return metrics


def retrieval_metrics(image_embeddings: np.ndarray, text_embeddings: np.ndarray,
                      caption_to_image: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compute both retrieval directions.

    Args:
        image_embeddings: (N, D) unit-length image vectors.
        text_embeddings: (5N, D) unit-length caption vectors.
        caption_to_image: (5N,) image index of each caption.

    Returns:
        (metrics dict with ``t2i_*`` and ``i2t_*`` keys, similarity matrix,
        text->image ranks).
    """
    similarity = text_embeddings @ image_embeddings.T  # cosine, since all rows are unit length
    t2i = text_to_image_ranks(similarity, caption_to_image)
    i2t = image_to_text_ranks(similarity, caption_to_image)
    metrics = {f"t2i_{k}": v for k, v in recall_at_k(t2i).items()}
    metrics.update({f"i2t_{k}": v for k, v in recall_at_k(i2t).items()})
    return metrics, similarity, t2i


# --------------------------------------------------------------------------- #
# Test-split helpers
# --------------------------------------------------------------------------- #
def test_split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return test metadata, its captions in long format, and caption->image mapping."""
    test_df = get_split(df, "test")
    captions = captions_long_format(test_df)
    return test_df, captions, captions["image_idx"].to_numpy()


def evaluate_model(encoder: ClipEncoder, df: pd.DataFrame, prompt_template: Optional[str] = None,
                   batch_size: int = config.DEFAULT_BATCH_SIZE) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate one model on the test split (embeddings are cached).

    Args:
        encoder: Loaded CLIP encoder.
        df: Full metadata table.
        prompt_template: Optional template such as ``"a photo of {caption}"``
            applied to every caption before encoding.
        batch_size: Image encoding batch size.

    Returns:
        (metrics, similarity matrix (5000, 1000), text->image ranks).
    """
    test_df, captions, caption_to_image = test_split_data(df)
    image_emb, _ = build_or_load_split_embeddings(encoder, encoder.model_id, df, "test", batch_size)
    texts = captions["caption"].tolist()
    tag = "test_captions"
    if prompt_template is not None:
        # Lower-case the first letter so "a photo of A dog..." reads naturally.
        texts = [prompt_template.format(caption=t[:1].lower() + t[1:]) for t in texts]
        tag = "test_captions_prompt"
    text_emb = build_or_load_text_embeddings(encoder, encoder.model_id, texts, tag)
    return retrieval_metrics(image_emb, text_emb, caption_to_image)


def _sync(device: torch.device) -> None:
    """Wait for queued GPU work so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure_timing(encoder: ClipEncoder, image_paths: Sequence[str], queries: Sequence[str],
                   index: ImageIndex, n_images: int = 256, batch_size: int = config.DEFAULT_BATCH_SIZE,
                   k: int = 10) -> dict[str, float]:
    """Measure indexing throughput and single-query latency.

    Indexing time is measured on ``n_images`` images (always freshly encoded,
    never from cache) and scaled to "seconds per 1000 images". Query latency
    is the mean over ``queries`` of text encoding + similarity + top-k, one
    query at a time, as in the app.

    Args:
        encoder: Loaded encoder.
        image_paths: Paths to sample from for the indexing benchmark.
        queries: Query strings for the latency benchmark.
        index: The index to search.
        n_images: How many images to encode for the benchmark.
        batch_size: Encoding batch size.
        k: Results per query.

    Returns:
        ``{"index_s_per_1000": ..., "query_ms": ...}``
    """
    paths = list(image_paths)[:n_images]
    encoder.encode_image_paths(paths[:batch_size], batch_size=batch_size, show_progress=False)  # warm-up
    _sync(encoder.device)
    start = time.perf_counter()
    encoder.encode_image_paths(paths, batch_size=batch_size, show_progress=False)
    _sync(encoder.device)
    index_seconds = time.perf_counter() - start

    encoder.encode_texts([queries[0]])  # warm-up
    latencies = []
    for query in queries:
        _sync(encoder.device)
        start = time.perf_counter()
        query_emb = encoder.encode_texts([query])[0]
        index.search(query_emb, k)
        latencies.append((time.perf_counter() - start) * 1000)
    return {"index_s_per_1000": index_seconds / len(paths) * 1000, "query_ms": float(np.mean(latencies))}


# --------------------------------------------------------------------------- #
# Failure analysis
# --------------------------------------------------------------------------- #
def find_failures(similarity: np.ndarray, t2i_ranks: np.ndarray, captions: pd.DataFrame,
                  test_df: pd.DataFrame, k: int = 5, n: int = 10, seed: int = config.SEED) -> list[dict]:
    """Pick ``n`` random captions whose correct image is NOT in the top ``k``.

    Args:
        similarity: (5000, 1000) caption x image cosine matrix.
        t2i_ranks: Rank of the correct image per caption.
        captions: Long-format captions of the test split.
        test_df: Test metadata (index aligned with similarity columns).
        k: Failure threshold.
        n: Number of examples.
        seed: Random seed.

    Returns:
        List of dicts consumed by :func:`src.viz.plot_failure_cases`.
    """
    failed = np.where(t2i_ranks > k)[0]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(failed, size=min(n, len(failed)), replace=False)
    cases = []
    for caption_row in chosen:
        scores = similarity[caption_row]
        top3 = np.argsort(-scores)[:3]
        correct = int(captions.loc[caption_row, "image_idx"])
        cases.append({
            "query": captions.loc[caption_row, "caption"],
            "rank": int(t2i_ranks[caption_row]),
            "top_paths": [test_df.loc[i, "abs_path"] for i in top3],
            "top_scores": [float(scores[i]) for i in top3],
            "top_captions": [test_df.loc[i, "caption_0"] for i in top3],
            "correct_path": test_df.loc[correct, "abs_path"],
            "correct_score": float(scores[correct]),
        })
    return cases


# --------------------------------------------------------------------------- #
# Custom test queries (manual Precision@5)
# --------------------------------------------------------------------------- #
def run_custom_queries(encoder: ClipEncoder, index: ImageIndex, df: pd.DataFrame,
                       queries: pd.DataFrame, k: int = 5) -> tuple[pd.DataFrame, Path]:
    """Search every query of test_queries.csv and write a CSV to annotate by hand.

    Each query produces ``k`` rows with an empty ``relevant (y/n)`` column. If
    an annotated file already exists, it is NOT overwritten: the new results
    go to ``custom_queries_results_new.csv`` instead.

    Args:
        encoder: Loaded encoder (normally ViT-B/32).
        index: Index over all 8000 images.
        df: Full metadata (aligned with the index).
        queries: Table with columns ``query_id, category, query``.
        k: Results per query.

    Returns:
        (results table, path it was written to).
    """
    rows = []
    for q in queries.itertuples(index=False):
        query_emb = encoder.encode_texts([q.query])[0]
        idx, scores = index.search(query_emb, k)
        for rank, (i, s) in enumerate(zip(idx, scores), start=1):
            rows.append({"query_id": q.query_id, "category": q.category, "query": q.query, "rank": rank,
                         "image_id": df.loc[i, "image_id"], "path": df.loc[i, "path"], "score": round(float(s), 4),
                         "caption_0": df.loc[i, "caption_0"], RELEVANT_COLUMN: ""})
    results = pd.DataFrame(rows)
    config.ensure_dirs()
    path = config.RESULTS_DIR / "custom_queries_results.csv"
    if path.exists():
        existing = pd.read_csv(path, keep_default_na=False)
        if RELEVANT_COLUMN in existing and (existing[RELEVANT_COLUMN].astype(str).str.strip() != "").any():
            path = config.RESULTS_DIR / "custom_queries_results_new.csv"
            print(f"[keep] annotations found in custom_queries_results.csv; writing new results to {path.name}")
    results.to_csv(path, index=False)
    return results, path


def precision_at_k_from_annotations(path: Path) -> Optional[pd.DataFrame]:
    """Compute Precision@K per category from a hand-annotated results CSV.

    Args:
        path: CSV written by :func:`run_custom_queries` with ``relevant (y/n)``
            filled with ``y`` or ``n``.

    Returns:
        DataFrame with per-category and overall precision (in %), or None if
        the column is still empty.
    """
    table = pd.read_csv(path, keep_default_na=False)
    labels = table[RELEVANT_COLUMN].astype(str).str.strip().str.lower()
    if not labels.isin(["y", "n"]).any():
        return None
    unlabeled = (~labels.isin(["y", "n"])).sum()
    if unlabeled:
        print(f"[warning] {unlabeled} rows are not labeled y/n and are ignored.")
    table = table[labels.isin(["y", "n"])].assign(hit=labels[labels.isin(["y", "n"])].eq("y"))
    per_query = table.groupby(["category", "query"], sort=False)["hit"].mean() * 100
    per_category = per_query.groupby(level=0, sort=False).mean().rename("Precision@5 (%)").to_frame()
    per_category.loc["ALL"] = per_query.mean()
    return per_category.round(1)


# --------------------------------------------------------------------------- #
# Multilingual (Vietnamese) compatibility check
# --------------------------------------------------------------------------- #
def check_multilingual_compatibility(ml_encoder: MultilingualTextEncoder, clip_encoder: ClipEncoder,
                                     index: ImageIndex,
                                     pairs: Sequence[tuple[str, str]] = tuple(config.VI_EN_CHECK_PAIRS),
                                     k: int = 5) -> tuple[bool, pd.DataFrame, str]:
    """Verify that Vietnamese queries land in the same space as CLIP ViT-B/32.

    For each (Vietnamese, English) pair we compare the top-``k`` images of
    the Vietnamese query (multilingual encoder) with those of the English
    query (CLIP's own text encoder). As a reference we also report the overlap
    for the English query encoded by the multilingual model.

    Args:
        ml_encoder: The multilingual text encoder.
        clip_encoder: CLIP ViT-B/32 encoder (the one that built ``index``).
        index: Index of ViT-B/32 image embeddings.
        pairs: (Vietnamese, English) query pairs.
        k: Top-k to compare.

    Returns:
        (passed, per-pair report, human-readable message).
    """
    if clip_encoder.model_id != config.MULTILINGUAL_IMAGE_MODEL:
        return False, pd.DataFrame(), (f"The multilingual encoder is aligned to {config.MULTILINGUAL_IMAGE_MODEL}, "
                                       f"not {clip_encoder.model_id}.")
    if index.embeddings.shape[1] != 512:
        return False, pd.DataFrame(), "Index dimension is not 512; wrong image model."
    rows = []
    for vi, en in pairs:
        top_en_clip = set(index.search(clip_encoder.encode_texts([en])[0], k)[0].tolist())
        top_vi_ml = set(index.search(ml_encoder.encode_texts([vi])[0], k)[0].tolist())
        top_en_ml = set(index.search(ml_encoder.encode_texts([en])[0], k)[0].tolist())
        rows.append({"vietnamese": vi, "english": en,
                     f"overlap VI(multilingual) vs EN(CLIP) /{k}": len(top_vi_ml & top_en_clip),
                     f"overlap EN(multilingual) vs EN(CLIP) /{k}": len(top_en_ml & top_en_clip)})
    report = pd.DataFrame(rows)
    mean_overlap = float(report.iloc[:, 2].mean())
    passed = mean_overlap >= config.VI_MIN_MEAN_OVERLAP
    message = (f"Mean top-{k} overlap between Vietnamese queries and their English translations: "
               f"{mean_overlap:.1f}/{k} (threshold {config.VI_MIN_MEAN_OVERLAP:.1f}). "
               + ("Feature ENABLED." if passed else
                  "Feature DISABLED: Vietnamese queries do not retrieve the same images as their English "
                  "translations, so the multilingual encoder is not reliably aligned with this image index."))
    return passed, report, message


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def to_markdown(df: pd.DataFrame, float_fmt: str = "{:.1f}") -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency).

    Args:
        df: Table to render (index is ignored; reset it first if needed).
        float_fmt: Format for float cells.

    Returns:
        Markdown string.
    """
    def cell(value) -> str:
        return float_fmt.format(value) if isinstance(value, (float, np.floating)) else str(value)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    divider = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def save_table(df: pd.DataFrame, name: str) -> tuple[Path, Path]:
    """Write a table to ``outputs/results/{name}.csv`` and ``.md``.

    Returns:
        (csv path, markdown path).
    """
    config.ensure_dirs()
    csv_path = config.RESULTS_DIR / f"{name}.csv"
    md_path = config.RESULTS_DIR / f"{name}.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(to_markdown(df) + "\n", encoding="utf-8")
    return csv_path, md_path


def metrics_row(model_id: str, metrics: dict[str, float], timing: Optional[dict[str, float]] = None,
                label: Optional[str] = None) -> dict:
    """Flatten metrics (and timing) into one row of the results table with readable column names."""
    row = {"model": label or config.model_display_name(model_id)}
    for direction, name in (("t2i", "T2I"), ("i2t", "I2T")):
        for k in KS:
            row[f"{name} R@{k}"] = round(metrics[f"{direction}_R@{k}"], 1)
        row[f"{name} MedR"] = metrics[f"{direction}_MedR"]
    if timing is not None:
        row["index s / 1000 img"] = round(timing["index_s_per_1000"], 2)
        row["query latency (ms)"] = round(timing["query_ms"], 2)
    return row


def free_gpu_memory() -> None:
    """Release cached GPU memory after deleting a model."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Command-line entry point
# --------------------------------------------------------------------------- #
def run_full_evaluation(model_ids: Sequence[str] = tuple(config.ALL_MODELS),
                        batch_size: int = config.DEFAULT_BATCH_SIZE) -> pd.DataFrame:
    """Evaluate the given models plus the prompt ablation and save all tables/figures.

    Args:
        model_ids: Hub ids to evaluate.
        batch_size: Image encoding batch size.

    Returns:
        The main results table.
    """
    from . import viz  # local import: matplotlib is only needed here

    config.set_seed()
    df = prepare_flickr8k()
    test_df, captions, _ = test_split_data(df)
    rows = []
    for model_id in model_ids:
        print(f"\n=== {model_id} ===")
        encoder = ClipEncoder(model_id)
        metrics, similarity, ranks = evaluate_model(encoder, df, batch_size=batch_size)
        test_index = ImageIndex(build_or_load_split_embeddings(encoder, model_id, df, "test")[0],
                                test_df["abs_path"].tolist())
        timing = measure_timing(encoder, test_df["abs_path"].tolist(),
                                captions["caption"].sample(50, random_state=config.SEED).tolist(),
                                test_index, batch_size=batch_size)
        rows.append(metrics_row(model_id, metrics, timing))
        if model_id == config.MAIN_MODEL:
            ablation_metrics, _, _ = evaluate_model(encoder, df, prompt_template=config.PROMPT_TEMPLATE,
                                                    batch_size=batch_size)
            ablation = pd.DataFrame([metrics_row(model_id, metrics, label="ViT-B/32 raw caption"),
                                     metrics_row(model_id, ablation_metrics,
                                                 label=f'ViT-B/32 "{config.PROMPT_TEMPLATE}"')])
            save_table(ablation, "ablation_prompt_template")
            failures = find_failures(similarity, ranks, captions, test_df)
            viz.save_figure(viz.plot_failure_cases(failures), "eval_failure_cases")
            queries = pd.read_csv(config.TEST_QUERIES_PATH)
            full_index = load_dataset_index(model_id, df, encoder, batch_size)
            run_custom_queries(encoder, full_index, df, queries)
        del encoder
        free_gpu_memory()
    results = pd.DataFrame(rows)
    save_table(results, "retrieval_results")
    columns = [f"T2I R@{k}" for k in KS] + [f"I2T R@{k}" for k in KS]
    viz.save_figure(viz.plot_metrics_bar(results, columns, "Flickr8k test retrieval (zero-shot CLIP)"),
                    "eval_recall_bar_chart")
    print("\n" + to_markdown(results))
    return results


def main() -> None:
    """Parse command-line arguments and run the evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate zero-shot CLIP retrieval on Flickr8k test.")
    parser.add_argument("--models", nargs="+", default=config.ALL_MODELS, help="Hub model ids")
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    run_full_evaluation(args.models, args.batch_size)


if __name__ == "__main__":
    main()
