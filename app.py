"""Gradio demo: search Flickr8k (or your own photos) with natural language using CLIP.

Run locally:            python app.py
Run with a public link: python app.py --share
From a notebook:        from app import SearchApp, build_demo
                        build_demo(SearchApp()).launch(share=True)

At startup the app LOADS the cached image embeddings from outputs/embeddings/
(built by notebook 01). Only if a cache file is missing does it encode images.
"""

from __future__ import annotations

import argparse
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import matplotlib

matplotlib.use("Agg")  # no display needed: figures are rendered to images for the browser
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src import config, viz  # noqa: E402
from src.data import IMAGE_EXTENSIONS, extract_images_from_zip, load_metadata, metadata_is_complete, \
    prepare_flickr8k, safe_open_image  # noqa: E402
from src.encoder import ClipEncoder, MultilingualTextEncoder  # noqa: E402
from src.evaluate import check_multilingual_compatibility  # noqa: E402
from src.index import ImageIndex, index_exists, load_dataset_index  # noqa: E402

EXAMPLE_QUERIES: list[str] = [
    "a dog running on the beach",
    "a person riding a bicycle in a park",
    "children playing in the snow",
    "a man climbing a rock wall",
    "a black and white dog catching a frisbee",
    "a group of people sitting at a table",
    "a surfer riding a big wave",
    "a girl in a pink dress",
]
VIETNAMESE_EXAMPLES: list[str] = [
    "một con chó đang chạy trên bãi biển",
    "trẻ em đang chơi trong tuyết",
    "một người đàn ông đang leo núi",
    "một cô gái mặc váy hồng",
]
MAX_OWN_IMAGES: int = 300
UPLOADS_DIR: Path = config.OUTPUT_DIR / "user_uploads"


class SearchApp:
    """Holds the loaded models and indexes, and implements every tab's logic."""

    def __init__(self, batch_size: int = config.DEFAULT_BATCH_SIZE, enable_vietnamese: bool = False) -> None:
        """Load metadata, the ViT-B/32 encoder and every cached index.

        Args:
            batch_size: Batch size used if an index has to be built.
            enable_vietnamese: Load the multilingual encoder at startup.
        """
        config.set_seed()
        self.batch_size = batch_size
        self.df: pd.DataFrame = load_metadata() if metadata_is_complete() else prepare_flickr8k()
        self.encoders: dict[str, ClipEncoder] = {}
        self.indexes: dict[str, ImageIndex] = {}

        # Main model: always available. If its cache is missing it is built once here.
        if not index_exists(config.MAIN_MODEL):
            print("[app] No cached ViT-B/32 index found - encoding all images once (a few minutes on GPU)...")
        self.indexes[config.MAIN_MODEL] = load_dataset_index(config.MAIN_MODEL, self.df,
                                                             self.get_encoder(config.MAIN_MODEL), batch_size)
        # Large model: offered only if notebook 01 already built its index.
        if index_exists(config.LARGE_MODEL):
            self.indexes[config.LARGE_MODEL] = load_dataset_index(config.LARGE_MODEL, self.df, None)
        else:
            print("[app] ViT-L/14 index not cached - only ViT-B/32 is offered in the model dropdown.")
        self.model_choices: dict[str, str] = {config.model_display_name(m): m for m in self.indexes}

        self.ml_encoder: Optional[MultilingualTextEncoder] = None
        self.vi_enabled: bool = False
        self.vi_status: str = "Not enabled yet. Click the button above to load the multilingual model and verify it."
        self.vi_report: pd.DataFrame = pd.DataFrame()
        if enable_vietnamese:
            self.enable_vietnamese()

    # ------------------------------------------------------------------ #
    def get_encoder(self, model_id: str) -> ClipEncoder:
        """Return a loaded encoder, loading it on first use (lazy, saves GPU memory)."""
        if model_id not in self.encoders:
            print(f"[app] loading {model_id} ...")
            self.encoders[model_id] = ClipEncoder(model_id)
        return self.encoders[model_id]

    def _gallery(self, index: ImageIndex, idx: np.ndarray, scores: np.ndarray) -> list[tuple[str, str]]:
        """Turn search results into (image path, label) pairs for gr.Gallery."""
        items = []
        for rank, (i, s) in enumerate(zip(idx, scores), start=1):
            label = f"#{rank}  cos={s:.3f}"
            if index.captions:
                label += f" | GT: {index.captions[i]}"
            items.append((index.paths[i], label))
        return items

    # ------------------------------------------------------------------ #
    # Tab 1: text -> image
    # ------------------------------------------------------------------ #
    def text_search(self, query: str, k: int, model_name: str) -> tuple[list, str]:
        """Encode a text query and return the top-k Flickr8k images.

        Args:
            query: Natural-language description.
            k: Number of results.
            model_name: Display name from the dropdown.

        Returns:
            (gallery items, markdown with latency).
        """
        if not query or not query.strip():
            gr.Warning("Please type a query.")
            return [], ""
        model_id = self.model_choices.get(model_name, config.MAIN_MODEL)
        encoder = self.get_encoder(model_id)
        index = self.indexes[model_id]
        start = time.perf_counter()
        query_emb = encoder.encode_texts([query.strip()])[0]
        idx, scores = index.search(query_emb, int(k))
        latency_ms = (time.perf_counter() - start) * 1000
        info = (f"**{model_name}** searched **{len(index):,}** images in **{latency_ms:.1f} ms** "
                f"(text encoding + cosine similarity + top-{int(k)}).")
        return self._gallery(index, idx, scores), info

    # ------------------------------------------------------------------ #
    # Tab 2: image -> image
    # ------------------------------------------------------------------ #
    def image_search(self, image: Optional[Image.Image], k: int, model_name: str) -> tuple[list, str]:
        """Return indexed images most similar to an uploaded image.

        Image and text embeddings share one space, so the same index and the
        same dot product serve image queries too.
        """
        if image is None:
            gr.Warning("Please upload an image.")
            return [], ""
        model_id = self.model_choices.get(model_name, config.MAIN_MODEL)
        encoder = self.get_encoder(model_id)
        index = self.indexes[model_id]
        start = time.perf_counter()
        query_emb = encoder.encode_images([image.convert("RGB")])[0]
        idx, scores = index.search(query_emb, int(k))
        latency_ms = (time.perf_counter() - start) * 1000
        return self._gallery(index, idx, scores), f"**{model_name}**: {latency_ms:.1f} ms"

    # ------------------------------------------------------------------ #
    # Tab 3: your own photos
    # ------------------------------------------------------------------ #
    def build_own_index(self, files: Optional[list[Any]]) -> tuple[Optional[dict], str, list]:
        """Read uploaded images / zip files, encode them and keep them in session state.

        Non-image files are skipped and listed. Images are re-saved as JPEG in
        outputs/user_uploads/<session id>/ so every format displays in the browser.

        Args:
            files: Paths of the uploaded files (Gradio gives str paths or file objects).

        Returns:
            (state dict with embeddings and paths, status markdown, preview gallery).
        """
        if not files:
            gr.Warning("Please upload some images or a .zip file first.")
            return None, "No files uploaded.", []
        session_dir = UPLOADS_DIR / uuid.uuid4().hex[:8]
        session_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        skipped: list[str] = []
        for f in files:
            file_path = Path(f if isinstance(f, str) else getattr(f, "name", str(f)))
            remaining = MAX_OWN_IMAGES - len(paths)
            if file_path.suffix.lower() == ".zip":
                saved, bad = extract_images_from_zip(file_path, session_dir, remaining)
                # zip images are named zip_0000.jpg etc.; rename to avoid clashes between zips
                for p in saved:
                    target = session_dir / f"{len(paths):04d}_{p.name}"
                    p.rename(target)
                    paths.append(target)
                skipped.extend(bad)
                continue
            if remaining <= 0:
                skipped.append(f"{file_path.name} (limit of {MAX_OWN_IMAGES} images reached)")
                continue
            image = safe_open_image(file_path)
            if image is None:
                skipped.append(file_path.name)
                continue
            target = session_dir / f"{len(paths):04d}_{file_path.stem}.jpg"
            image.save(target, format="JPEG", quality=95)
            paths.append(target)
        if not paths:
            return None, "No valid images found. Skipped: " + ", ".join(skipped[:20]), []
        encoder = self.get_encoder(config.MAIN_MODEL)
        start = time.perf_counter()
        embeddings = encoder.encode_image_paths([str(p) for p in paths], batch_size=self.batch_size,
                                                show_progress=False, num_workers=0)
        seconds = time.perf_counter() - start
        state = {"embeddings": embeddings, "paths": [str(p) for p in paths]}
        status = f"Indexed **{len(paths)}** images with ViT-B/32 in {seconds:.1f} s."
        if skipped:
            status += f"\n\nSkipped {len(skipped)} file(s) that are not readable images: " + ", ".join(skipped[:20])
        preview = [(str(p), p.name) for p in paths[:24]]
        return state, status, preview

    def own_search(self, query: str, k: int, state: Optional[dict]) -> tuple[list, str]:
        """Search the temporary in-memory index of uploaded photos by text."""
        if not state:
            gr.Warning("Build the index first (upload photos, then click 'Build index').")
            return [], ""
        if not query or not query.strip():
            gr.Warning("Please type a query.")
            return [], ""
        index = ImageIndex(embeddings=state["embeddings"], paths=state["paths"])
        start = time.perf_counter()
        idx, scores = index.search(self.get_encoder(config.MAIN_MODEL).encode_texts([query.strip()])[0], int(k))
        latency_ms = (time.perf_counter() - start) * 1000
        return self._gallery(index, idx, scores), f"Searched {len(index)} photos in {latency_ms:.1f} ms."

    # ------------------------------------------------------------------ #
    # Tab 4: how CLIP scores
    # ------------------------------------------------------------------ #
    def score_captions(self, image: Optional[Image.Image], captions_text: str) -> tuple[Any, pd.DataFrame, str]:
        """Zero-shot matching of one image against several candidate captions.

        cosine_i = <image_emb, text_emb_i>  (both unit length)
        p_i      = softmax(logit_scale * cosine)_i

        logit_scale (about 100) is CLIP's learned inverse temperature: small
        differences in cosine (e.g. 0.30 vs 0.25) become large differences in
        probability, exactly as in CLIP's contrastive training objective.
        """
        captions = [c.strip() for c in (captions_text or "").splitlines() if c.strip()]
        if image is None or len(captions) < 2:
            gr.Warning("Upload an image and enter at least two captions (one per line).")
            return None, pd.DataFrame(), ""
        encoder = self.get_encoder(config.MAIN_MODEL)
        image_emb = encoder.encode_images([image.convert("RGB")])[0]
        text_emb = encoder.encode_texts(captions)
        cosines = text_emb @ image_emb
        logits = encoder.logit_scale * cosines
        probabilities = np.exp(logits - logits.max())  # subtract max for numerical stability
        probabilities /= probabilities.sum()
        fig = viz.plot_caption_probabilities(captions, probabilities, cosines, encoder.logit_scale)
        plt.close(fig)  # Gradio renders the Figure object; free pyplot's reference
        table = pd.DataFrame({"caption": captions, "cosine": np.round(cosines, 4),
                              "logit (scale x cos)": np.round(logits, 2),
                              "probability": np.round(probabilities, 4)})
        table = table.sort_values("probability", ascending=False)
        note = (f"logit_scale = exp(learned parameter) = **{encoder.logit_scale:.2f}** "
                f"(temperature tau = {1 / encoder.logit_scale:.4f}). "
                f"Cosines differ by only {cosines.max() - cosines.min():.3f}, yet the softmax is confident.")
        return fig, table, note

    # ------------------------------------------------------------------ #
    # Tab 5: Vietnamese queries (optional)
    # ------------------------------------------------------------------ #
    def enable_vietnamese(self) -> tuple[str, pd.DataFrame]:
        """Load the multilingual text encoder and verify it against the ViT-B/32 index.

        Returns:
            (status markdown, per-pair overlap report).
        """
        if self.ml_encoder is None:
            try:
                self.ml_encoder = MultilingualTextEncoder()
            except Exception as exc:  # missing package, no internet, ...
                self.vi_status = f"Could not load {config.MULTILINGUAL_TEXT_MODEL}: {exc}"
                return self.vi_status, self.vi_report
        passed, report, message = check_multilingual_compatibility(
            self.ml_encoder, self.get_encoder(config.MAIN_MODEL), self.indexes[config.MAIN_MODEL])
        self.vi_enabled, self.vi_report, self.vi_status = passed, report, message
        print(f"[app] Vietnamese check: {message}")
        return message, report

    def vietnamese_search(self, query: str, k: int) -> tuple[list, str]:
        """Search Flickr8k with a Vietnamese query (multilingual text encoder + CLIP image index)."""
        if not self.vi_enabled or self.ml_encoder is None:
            gr.Warning("Vietnamese search is disabled. " + self.vi_status)
            return [], self.vi_status
        if not query or not query.strip():
            gr.Warning("Please type a query.")
            return [], ""
        index = self.indexes[config.MAIN_MODEL]
        start = time.perf_counter()
        idx, scores = index.search(self.ml_encoder.encode_texts([query.strip()])[0], int(k))
        latency_ms = (time.perf_counter() - start) * 1000
        return self._gallery(index, idx, scores), f"Multilingual encoder + ViT-B/32 index: {latency_ms:.1f} ms"


def build_demo(app: SearchApp) -> gr.Blocks:
    """Create the Gradio interface for a loaded :class:`SearchApp`.

    Args:
        app: The loaded application state.

    Returns:
        A ``gr.Blocks`` demo; call ``.launch()`` on it.
    """
    model_names = list(app.model_choices)
    default_model = config.model_display_name(config.MAIN_MODEL)
    gallery_kwargs = {"columns": 4, "height": "auto", "object_fit": "contain", "show_label": False}

    with gr.Blocks(title="CLIP Image Search") as demo:
        gr.Markdown("# CLIP image search on Flickr8k\nZero-shot image retrieval with OpenAI CLIP "
                    f"({len(app.df):,} indexed images). Scores are cosine similarities between "
                    "L2-normalized CLIP embeddings.")

        with gr.Tab("Text → Image search"):
            with gr.Row():
                query = gr.Textbox(label="Describe the image you are looking for",
                                   placeholder="a person riding a bicycle in a park", scale=4)
                search_btn = gr.Button("Search", variant="primary", scale=1)
            with gr.Row():
                k = gr.Slider(1, 20, value=8, step=1, label="Top-K")
                model = gr.Dropdown(model_names, value=default_model, label="CLIP model")
            info = gr.Markdown()
            gallery = gr.Gallery(**gallery_kwargs)
            search_btn.click(app.text_search, [query, k, model], [gallery, info])
            query.submit(app.text_search, [query, k, model], [gallery, info])
            gr.Examples([[q, 8, default_model] for q in EXAMPLE_QUERIES], inputs=[query, k, model],
                        outputs=[gallery, info], fn=app.text_search, run_on_click=True, cache_examples=False,
                        label="Example queries (click to run)")

        with gr.Tab("Image → Image search"):
            with gr.Row():
                query_image = gr.Image(type="pil", label="Query image", height=300)
                with gr.Column():
                    k2 = gr.Slider(1, 20, value=8, step=1, label="Top-K")
                    model2 = gr.Dropdown(model_names, value=default_model, label="CLIP model")
                    image_btn = gr.Button("Find similar images", variant="primary")
                    info2 = gr.Markdown()
            gallery2 = gr.Gallery(**gallery_kwargs)
            image_btn.click(app.image_search, [query_image, k2, model2], [gallery2, info2])
            sample_paths = app.df[app.df["split"] == "test"]["abs_path"].sample(3, random_state=config.SEED).tolist()
            gr.Examples([[p] for p in sample_paths], inputs=[query_image], label="Example query images")

        with gr.Tab("Search your own photos"):
            gr.Markdown(f"Upload several images or a **.zip** of images (max {MAX_OWN_IMAGES}). "
                        "Non-image files are skipped. The index lives only in this browser session "
                        "and uses CLIP ViT-B/32.")
            own_state = gr.State(None)
            files = gr.File(file_count="multiple", file_types=["image", ".zip"], type="filepath",
                            label="Your photos or a .zip")
            build_btn = gr.Button("Build index", variant="primary")
            own_status = gr.Markdown()
            preview = gr.Gallery(label="Indexed photos (first 24)", columns=8, height=200)
            with gr.Row():
                own_query = gr.Textbox(label="Search your photos", placeholder="my cat sleeping on the sofa", scale=4)
                own_k = gr.Slider(1, 20, value=5, step=1, label="Top-K", scale=1)
                own_btn = gr.Button("Search", variant="primary", scale=1)
            own_info = gr.Markdown()
            own_gallery = gr.Gallery(**gallery_kwargs)
            build_btn.click(app.build_own_index, [files], [own_state, own_status, preview])
            own_btn.click(app.own_search, [own_query, own_k, own_state], [own_gallery, own_info])
            own_query.submit(app.own_search, [own_query, own_k, own_state], [own_gallery, own_info])

        with gr.Tab("How CLIP scores"):
            gr.Markdown("CLIP compares one image with every candidate caption by **cosine similarity**, "
                        "multiplies by its learned **logit_scale** and applies a **softmax** - the same "
                        "computation as one row of its contrastive training loss.")
            with gr.Row():
                score_image = gr.Image(type="pil", label="Image", height=300)
                score_captions = gr.Textbox(lines=6, label="Candidate captions (one per line)",
                                            placeholder="a dog running on the beach\na cat on a sofa\na busy street")
            score_btn = gr.Button("Score captions", variant="primary")
            score_note = gr.Markdown()
            score_plot = gr.Plot(label="Softmax probabilities")
            score_table = gr.Dataframe(label="Raw cosine similarities and probabilities")
            score_btn.click(app.score_captions, [score_image, score_captions], [score_plot, score_table, score_note])
            examples = []
            for _, row in app.df[app.df["split"] == "test"].sample(2, random_state=1).iterrows():
                distractors = ["a cat sleeping on a sofa", "a city street at night with cars",
                               "a plate of food on a table"]
                examples.append([row["abs_path"], "\n".join([row["caption_0"], *distractors])])
            gr.Examples(examples, inputs=[score_image, score_captions], label="Examples (true caption first)")

        with gr.Tab("Vietnamese queries (optional)"):
            gr.Markdown(f"Uses **{config.MULTILINGUAL_TEXT_MODEL}** as the text encoder. It was distilled to "
                        "map sentences in 50+ languages onto CLIP ViT-B/32's text embeddings, so it can query "
                        "the unchanged ViT-B/32 image index. Enabling runs a compatibility check: Vietnamese "
                        "queries must retrieve overlapping top-5 images with their English translations.")
            enable_btn = gr.Button("Enable Vietnamese queries (load model + run check)")
            vi_status = gr.Markdown(app.vi_status)
            vi_report = gr.Dataframe(value=app.vi_report, label="Compatibility check (top-5 overlap per pair)")
            with gr.Row():
                vi_query = gr.Textbox(label="Truy vấn tiếng Việt", placeholder="một con chó đang chạy trên bãi biển",
                                      scale=4)
                vi_k = gr.Slider(1, 20, value=8, step=1, label="Top-K", scale=1)
                vi_btn = gr.Button("Tìm kiếm", variant="primary", scale=1)
            vi_info = gr.Markdown()
            vi_gallery = gr.Gallery(**gallery_kwargs)
            enable_btn.click(app.enable_vietnamese, None, [vi_status, vi_report])
            vi_btn.click(app.vietnamese_search, [vi_query, vi_k], [vi_gallery, vi_info])
            vi_query.submit(app.vietnamese_search, [vi_query, vi_k], [vi_gallery, vi_info])
            gr.Examples([[q] for q in VIETNAMESE_EXAMPLES], inputs=[vi_query], label="Ví dụ")
    return demo


def launch(demo: gr.Blocks, share: bool = False, port: Optional[int] = None) -> None:
    """Launch the demo, allowing Gradio to serve images from the data/output folders.

    Args:
        demo: The Blocks app.
        share: Create a public *.gradio.live link (needed on Colab).
        port: Optional server port.
    """
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    demo.queue().launch(share=share, server_port=port,
                        allowed_paths=[str(config.DATA_DIR), str(config.OUTPUT_DIR)])


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="CLIP image search demo")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--vietnamese", action="store_true", help="enable Vietnamese queries at startup")
    args = parser.parse_args()
    app = SearchApp(batch_size=args.batch_size, enable_vietnamese=args.vietnamese)
    launch(build_demo(app), share=args.share, port=args.port)


if __name__ == "__main__":
    main()
