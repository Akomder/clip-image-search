"""Generate the three project notebooks with nbformat.

Usage (from the project root):
    python tools/make_notebooks.py

Edit the cell text below and re-run to regenerate notebooks/*.ipynb.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def md(text: str) -> nbformat.NotebookNode:
    """Create a markdown cell from an indented triple-quoted string."""
    return new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str) -> nbformat.NotebookNode:
    """Create a code cell from an indented triple-quoted string."""
    return new_code_cell(textwrap.dedent(text).strip())


def write_notebook(name: str, cells: list[nbformat.NotebookNode]) -> Path:
    """Write cells to notebooks/{name} with a Python 3 + GPU (Colab) metadata header."""
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    path = NOTEBOOK_DIR / name
    nbformat.validate(nb)
    nbformat.write(nb, path)
    return path


# --------------------------------------------------------------------------- #
# Shared setup cells (identical in every notebook)
# --------------------------------------------------------------------------- #
SETUP_MD = md(r'''
    ## 0. Setup

    This cell finds the project folder and makes `src/` importable. It works when:

    * the notebook is opened from a **cloned GitHub repo** (local Jupyter or Colab),
    * the project was **uploaded to Colab as `clip-image-search.zip`** (drag it into the Files panel, into `/content`),
    * or you set `REPO_URL` below and the cell clones it.

    Set `USE_DRIVE = True` to keep `data/` and `outputs/` on Google Drive, so the downloaded images and the
    cached embeddings survive a Colab runtime reset and are shared between the three notebooks
    (each Colab notebook runs on its own machine).
''')

SETUP_CODE = code(r'''
    import os
    import subprocess
    import sys
    import zipfile
    from glob import glob
    from pathlib import Path

    REPO_URL = ""                       # optional, e.g. "https://github.com/<user>/clip-image-search.git"
    ZIP_NAME = "clip-image-search.zip"  # uploaded zip in /content (Colab)
    USE_DRIVE = False                   # True: store data/ and outputs/ on Google Drive

    IN_COLAB = "google.colab" in sys.modules


    def find_project_root() -> Path | None:
        """Return the folder that contains src/config.py, or None."""
        for candidate in (Path.cwd(), Path.cwd().parent, Path("/content/clip-image-search")):
            if (candidate / "src" / "config.py").exists():
                return candidate.resolve()
        hits = glob("/content/*/src/config.py") + glob("/content/*/*/src/config.py")
        hits = [h for h in hits if "/drive/" not in h]
        return Path(hits[0]).parent.parent if hits else None


    ROOT = find_project_root()
    if ROOT is None and IN_COLAB and Path("/content", ZIP_NAME).exists():
        with zipfile.ZipFile(Path("/content", ZIP_NAME)) as zf:
            zf.extractall("/content")
        ROOT = find_project_root()
    if ROOT is None and REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/clip-image-search"], check=True)
        ROOT = find_project_root()
    if ROOT is None:
        raise FileNotFoundError("Project not found. Upload clip-image-search.zip to /content, "
                                "set REPO_URL, or open this notebook from inside the project folder.")

    if USE_DRIVE and IN_COLAB:
        from google.colab import drive
        drive.mount("/content/drive")
        persist = Path("/content/drive/MyDrive/clip-image-search-cache")
        os.environ["CLIP_DATA_DIR"] = str(persist / "data")      # read by src/config.py
        os.environ["CLIP_OUTPUT_DIR"] = str(persist / "outputs")

    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    print("Project root:", ROOT)
''')

INSTALL_CODE = code(r'''
    # Install the pinned dependencies (Colab already has torch; we do not reinstall it).
    # On a local machine, create a virtual environment and run `pip install -r requirements.txt` instead.
    if IN_COLAB:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    else:
        print("Not on Colab: assuming requirements.txt is already installed in this environment.")
''')


# --------------------------------------------------------------------------- #
# Notebook 01: data, dataset description, index, demo
# --------------------------------------------------------------------------- #
def notebook_01() -> list[nbformat.NotebookNode]:
    """Cells of 01_data_index_and_demo.ipynb."""
    return [
        md(r'''
            # 01 - Data, dataset description, search index and demo

            **Project:** Image-based information retrieval with CLIP (Radford et al., 2021).
            We search a collection of photos with a natural-language description such as
            *"a person riding a bicycle in a park"* - zero-shot, without any training.

            This notebook:
            1. installs the dependencies,
            2. downloads **Flickr8k** and saves it to `data/flickr8k/`,
            3. describes the dataset (counts, caption lengths, frequent words, samples),
            4. encodes all 8000 images with CLIP and caches the embeddings (the *search index*),
            5. runs a few test searches,
            6. launches the Gradio app with a public link.

            > Runtime: **GPU (T4)** - *Runtime > Change runtime type > T4 GPU*. On CPU everything still works, only slower.
        '''),
        SETUP_MD,
        SETUP_CODE,
        INSTALL_CODE,
        md(r'''
            ## 1. Imports, seed and device
            fp16 is used on the GPU (half the memory, about twice the speed); fp32 on the CPU.
        '''),
        code(r'''
            import time

            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            import torch

            from src import config, data, viz
            from src.encoder import ClipEncoder
            from src.index import build_or_load_full_index, index_exists, load_dataset_index

            config.set_seed()
            config.ensure_dirs()
            DEVICE = config.get_device()
            print("Device:", DEVICE, "| dtype:", config.get_dtype(DEVICE))
            if DEVICE.type == "cuda":
                print("GPU:", torch.cuda.get_device_name(0))
            BATCH_SIZE = config.DEFAULT_BATCH_SIZE if DEVICE.type == "cuda" else 16
        '''),
        md(r'''
            ## 2. Download Flickr8k (once)

            Source: Hugging Face mirror **`jxie/flickr8k`** of Flickr8k (Hodosh, Young & Hockenmaier, 2013).
            Each row holds one photo from Flickr and **5 captions written by different people**.
            The schema is checked on load; if the mirror ever changes, the cell fails with a clear message.

            Images are written to `data/flickr8k/images/` and listed in `data/flickr8k/metadata.csv`
            (`image_id, split, path, caption_0..caption_4`). Re-running skips the download.
        '''),
        code(r'''
            df = data.prepare_flickr8k()
            print(df.shape)
            df.head()
        '''),
        md(r'''
            ## 3. Dataset description

            ### 3.1 Images and captions per split
            We use **all 8000 images** as the demo search collection, and the **1000 test images with their 5000
            captions** for the quantitative evaluation (notebook 03).
        '''),
        code(r'''
            summary = data.split_summary(df)
            display(summary)
            fig = viz.plot_split_counts(summary)
            viz.save_figure(fig, "data_split_counts")
            plt.show()
        '''),
        md(r'''
            ### 3.2 Caption length
            CLIP's text encoder reads at most **77 tokens**. Flickr8k captions are short, so nothing is truncated.
        '''),
        code(r'''
            lengths = data.caption_lengths(df)
            display(lengths.describe().round(2).to_frame().T)
            fig = viz.plot_caption_length_hist(lengths)
            viz.save_figure(fig, "data_caption_length_hist")
            plt.show()
        '''),
        md(r'''
            ### 3.3 Most frequent words
            The vocabulary shows what the collection is about: people, dogs, outdoor scenes, colours and actions.
            Good queries for the demo use these concepts.
        '''),
        code(r'''
            words = data.top_words(df, n=30)
            print("Vocabulary size:", data.vocabulary_size(df), "distinct words")
            fig = viz.plot_top_words(words)
            viz.save_figure(fig, "data_top_words")
            plt.show()
        '''),
        md(r'''
            ### 3.4 Sample images with their five captions
            The five captions describe the same photo with different levels of detail - this is why
            evaluation counts a hit for *any* of an image's captions (image-to-text) and runs every caption
            as a separate query (text-to-image).
        '''),
        code(r'''
            fig = viz.plot_sample_grid(df, n=8)
            viz.save_figure(fig, "data_sample_grid")
            plt.show()
        '''),
        md(r'''
            ## 4. Build the search index with CLIP ViT-B/32

            For every image: preprocess (resize to 224, centre-crop, normalize) -> vision transformer ->
            `visual_projection` -> **L2-normalize**. After normalization the dot product of two vectors equals
            their cosine similarity, so searching is one matrix-vector product.

            Embeddings are cached as `outputs/embeddings/clip-vit-base-patch32_{train,validation,test}.npy`.
            The app and the other notebooks load these files instead of re-encoding.
        '''),
        code(r'''
            encoder = ClipEncoder(config.MAIN_MODEL)
            print("Embedding dimension:", encoder.embedding_dim, "| logit_scale:", round(encoder.logit_scale, 2))

            start = time.perf_counter()
            index = load_dataset_index(config.MAIN_MODEL, df, encoder, batch_size=BATCH_SIZE)
            print(f"Index ready: {index.embeddings.shape} in {time.perf_counter() - start:.1f} s "
                  "(near 0 s means it was loaded from the cache)")
            print("Row norms (should all be 1):", np.round(np.linalg.norm(index.embeddings[:5], axis=1), 4))
        '''),
        md(r'''
            ## 5. Optional: index for CLIP ViT-L/14

            The larger model (patch size 14, 24 layers, 768-d embeddings) is more accurate but about
            **5-10x slower**. If its index exists, the app adds it to the model dropdown.
            On a T4 this takes several minutes; set `BUILD_LARGE_INDEX = False` to skip.
        '''),
        code(r'''
            BUILD_LARGE_INDEX = True

            if BUILD_LARGE_INDEX:
                large_encoder = ClipEncoder(config.LARGE_MODEL)
                start = time.perf_counter()
                build_or_load_full_index(large_encoder, config.LARGE_MODEL, df, batch_size=BATCH_SIZE)
                print(f"ViT-L/14 index ready in {time.perf_counter() - start:.1f} s")
                del large_encoder
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print("ViT-L/14 index cached:", index_exists(config.LARGE_MODEL))
        '''),
        md(r'''
            ## 6. Test searches

            Encode the query text with the same CLIP model, then rank all 8000 images by cosine similarity.
            The acceptance test: *"a dog running on the beach"* must return relevant images.
        '''),
        code(r'''
            def show_search(query: str, k: int = 5, save_as: str | None = None) -> None:
                """Search the Flickr8k index and plot the top-k images with scores and a ground-truth caption."""
                start = time.perf_counter()
                idx, scores = index.search(encoder.encode_texts([query])[0], k)
                ms = (time.perf_counter() - start) * 1000
                fig = viz.plot_query_results(query, [index.paths[i] for i in idx], scores,
                                             [index.captions[i] for i in idx],
                                             title=f'Query: "{query}"  ({ms:.1f} ms, {len(index)} images)')
                if save_as:
                    viz.save_figure(fig, save_as)
                plt.show()


            show_search("a dog running on the beach", save_as="demo_dog_running_on_the_beach")
        '''),
        code(r'''
            for i, q in enumerate(["a person riding a bicycle in a park", "children playing in the snow",
                                   "a man climbing a rock wall"]):
                show_search(q, save_as=f"demo_query_{i + 1}")
        '''),
        md(r'''
            ## 7. Optional: Vietnamese queries - compatibility check

            `sentence-transformers/clip-ViT-B-32-multilingual-v1` is a multilingual text encoder trained by
            **knowledge distillation** (Reimers & Gurevych, 2020) to reproduce CLIP ViT-B/32's English text
            embeddings for translations in 50+ languages. If that works, a Vietnamese query can search the
            **unchanged** ViT-B/32 image index.

            We verify it: for each Vietnamese/English pair we compare the top-5 images of the Vietnamese query
            (multilingual encoder) with those of the English query (CLIP's own text encoder). The feature is
            enabled in the app only if the mean overlap is at least `config.VI_MIN_MEAN_OVERLAP`.
            The second overlap column (English through the multilingual model) is a reference for how close
            the student model gets to its teacher in the best case.
        '''),
        code(r'''
            from src.encoder import MultilingualTextEncoder
            from src.evaluate import check_multilingual_compatibility

            RUN_VI_CHECK = True

            if RUN_VI_CHECK:
                ml_encoder = MultilingualTextEncoder()
                passed, report, message = check_multilingual_compatibility(ml_encoder, encoder, index)
                display(report)
                print(message)
                report.to_csv(config.RESULTS_DIR / "vietnamese_compatibility_check.csv", index=False)
                for vi, en in config.VI_EN_CHECK_PAIRS[:2]:
                    idx, scores = index.search(ml_encoder.encode_texts([vi])[0], 5)
                    fig = viz.plot_query_results(vi, [index.paths[i] for i in idx], scores,
                                                 [index.captions[i] for i in idx],
                                                 title=f'Vietnamese query: "{vi}"  (English: "{en}")')
                    viz.save_figure(fig, "demo_vietnamese_" + en.replace(" ", "_"))
                    plt.show()
                del ml_encoder
        '''),
        md(r'''
            ## 8. Launch the Gradio app

            We free the encoders used above, then start the app in this notebook. It **loads the cached
            embeddings** (no re-encoding) and prints a public `https://....gradio.live` link (valid for 72 h
            while this runtime is alive). Tabs:

            1. **Text -> Image search** 2. **Image -> Image search** 3. **Search your own photos**
            4. **How CLIP scores** 5. **Vietnamese queries** (click *Enable* to load and verify the model)

            Alternative from a terminal: `python app.py --share` (add `--vietnamese` to enable tab 5 at startup).
        '''),
        code(r'''
            del encoder
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

            from app import SearchApp, build_demo, launch

            search_app = SearchApp(batch_size=BATCH_SIZE)
            demo = build_demo(search_app)
            launch(demo, share=True)
        '''),
        md(r'''
            ## 9. Optional: download the outputs
            Colab files disappear when the runtime is recycled. This zips `outputs/` (figures, tables and
            embeddings) so you can download it from the Files panel.
        '''),
        code(r'''
            import shutil

            archive = shutil.make_archive(str(ROOT / "outputs_backup"), "zip", root_dir=config.OUTPUT_DIR)
            print("Created", archive)
        '''),
    ]


# --------------------------------------------------------------------------- #
# Notebook 02: CLIP under the hood
# --------------------------------------------------------------------------- #
def notebook_02() -> list[nbformat.NotebookNode]:
    """Cells of 02_clip_under_the_hood.ipynb."""
    return [
        md(r'''
            # 02 - CLIP under the hood (ViT-B/32)

            Instead of calling `model.get_image_features(...)` as a black box, we open the model and follow
            one image and one caption through every stage, printing the real tensor shapes. Then we reproduce
            CLIP's **contrastive (InfoNCE) loss** on a small batch, visualize **attention**, and look at the
            joint embedding space with **t-SNE**.

            CLIP in one sentence: two encoders (image and text) are trained together on 400M image-text pairs
            so that the cosine similarity of a matching pair is high and of every non-matching pair in the batch is low.
        '''),
        SETUP_MD,
        SETUP_CODE,
        INSTALL_CODE,
        md(r'''
            ## 1. Load the model and one test image

            We load CLIP ViT-B/32 in **fp32** (exact comparisons below) and with `attn_implementation="eager"`:
            the default fused attention kernel (SDPA) does not return attention weights, the eager
            implementation does.
        '''),
        code(r'''
            import math

            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            import torch
            import torch.nn.functional as F
            from PIL import Image
            from sklearn.manifold import TSNE

            from src import config, data, viz
            from src.encoder import ClipEncoder
            from src.index import build_or_load_split_embeddings

            config.set_seed()
            df = data.prepare_flickr8k()
            test_df = data.get_split(df, "test")

            enc = ClipEncoder(config.MAIN_MODEL, dtype=torch.float32, attn_implementation="eager")
            model, processor, device = enc.model, enc.processor, enc.device
            print("Loaded", config.MAIN_MODEL, "on", device)
        '''),
        md(r'''
            ## 2. The main components and their sizes

            | component | role |
            |---|---|
            | `vision_model` | Vision Transformer: image -> 768-d vector (the [CLS] token) |
            | `text_model` | causal Transformer: caption -> 512-d vector (the end-of-text token) |
            | `visual_projection` | linear map 768 -> 512 into the shared space (no bias) |
            | `text_projection` | linear map 512 -> 512 into the shared space (no bias) |
            | `logit_scale` | one learned scalar: log of the inverse temperature |
        '''),
        code(r'''
            def count_parameters(module: torch.nn.Module) -> int:
                """Number of parameters of a module."""
                return sum(p.numel() for p in module.parameters())


            components = {
                "vision_model": model.vision_model,
                "text_model": model.text_model,
                "visual_projection": model.visual_projection,
                "text_projection": model.text_projection,
            }
            rows = [{"component": name, "parameters": count_parameters(m)} for name, m in components.items()]
            rows.append({"component": "logit_scale", "parameters": model.logit_scale.numel()})
            table = pd.DataFrame(rows)
            table["share (%)"] = (100 * table["parameters"] / count_parameters(model)).round(2)
            display(table)
            print(f"Total: {count_parameters(model):,} parameters")
            print("visual_projection:", model.visual_projection)
            print("text_projection:  ", model.text_projection)
        '''),
        code(r'''
            vc, tc = model.config.vision_config, model.config.text_config
            print(f"Vision: image {vc.image_size}px, patch {vc.patch_size}px, width {vc.hidden_size}, "
                  f"{vc.num_hidden_layers} layers, {vc.num_attention_heads} heads")
            print(f"Text:   vocab {tc.vocab_size}, context {tc.max_position_embeddings} tokens, width {tc.hidden_size}, "
                  f"{tc.num_hidden_layers} layers, {tc.num_attention_heads} heads")
            print("Shared embedding dimension:", model.config.projection_dim)
        '''),
        md(r'''
            ## 3. Vision path, step by step

            ### 3.1 Preprocessing -> `pixel_values`
            The processor resizes the shorter side to 224, centre-crops 224x224, scales to [0, 1] and normalizes
            each channel with CLIP's training mean/std. Result: a tensor of shape **(batch, 3, 224, 224)**.
        '''),
        code(r'''
            row = test_df.iloc[0]
            image = Image.open(row["abs_path"]).convert("RGB")
            print("Original image size (W, H):", image.size)

            pixel_values = processor.image_processor(images=image, return_tensors="pt")["pixel_values"].to(device)
            print("pixel_values:", tuple(pixel_values.shape), "  (batch, channels, height, width)")
            print("mean:", processor.image_processor.image_mean, " std:", processor.image_processor.image_std)


            def to_display(pixels: torch.Tensor) -> np.ndarray:
                """Undo CLIP normalization so the model's 224x224 input can be shown as an image."""
                mean = torch.tensor(processor.image_processor.image_mean).view(3, 1, 1)
                std = torch.tensor(processor.image_processor.image_std).view(3, 1, 1)
                return (pixels.detach().cpu()[0] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(image); axes[0].set_title(f"original {image.size}")
            axes[1].imshow(to_display(pixel_values)); axes[1].set_title("model input 224x224 (after crop)")
            for ax in axes: ax.axis("off")
            fig.suptitle(viz.wrap(row["caption_0"], 80))
            viz.save_figure(fig, "hood_preprocessing")
            plt.show()
        '''),
        md(r'''
            ### 3.2 Patch embeddings + class token + position embeddings

            * A **Conv2d with kernel = stride = 32** cuts the 224x224 image into a 7x7 grid of 32x32 patches and
              linearly maps each patch (3*32*32 = 3072 numbers) to a 768-d vector -> (1, 768, 7, 7).
            * Flatten the grid -> **49 patch tokens** of size 768.
            * Prepend a learned **[CLS] token** -> 50 tokens. After the transformer it summarizes the whole image.
            * Add learned **position embeddings** (one per position, 50 x 768) - otherwise the transformer
              would not know where each patch came from.

            We rebuild this by hand and check it equals the library's `embeddings` module.
        '''),
        code(r'''
            emb = model.vision_model.embeddings
            with torch.no_grad():
                patch_grid = emb.patch_embedding(pixel_values)
                print("1. patch_embedding (Conv2d 32x32/32):", tuple(patch_grid.shape), "(batch, width, 7, 7)")
                patch_tokens = patch_grid.flatten(2).transpose(1, 2)
                print("2. flatten to tokens:              ", tuple(patch_tokens.shape), "(batch, 49 patches, width)")
                cls_token = emb.class_embedding.expand(1, 1, -1)
                tokens = torch.cat([cls_token, patch_tokens], dim=1)
                print("3. prepend [CLS]:                  ", tuple(tokens.shape))
                positions = torch.arange(tokens.shape[1], device=device).unsqueeze(0)
                pos_emb = emb.position_embedding(positions)
                print("4. position embeddings:            ", tuple(pos_emb.shape))
                x = tokens + pos_emb
                print("5. tokens + positions:             ", tuple(x.shape))
                print("Matches model.vision_model.embeddings:", torch.allclose(x, emb(pixel_values), atol=1e-5))
        '''),
        md(r'''
            ### 3.3 Transformer layers

            A LayerNorm (`pre_layrnorm` - the typo is in the library) is applied, then 12 transformer layers
            (self-attention + MLP, residual connections). Every layer keeps the shape **(1, 50, 768)**: tokens are
            refined, not added or removed. `hidden_states[0]` is the input of layer 1, `hidden_states[12]` the output
            of layer 12.
        '''),
        code(r'''
            with torch.no_grad():
                x_in = model.vision_model.pre_layrnorm(x)
                vision_out = model.vision_model(pixel_values=pixel_values, output_hidden_states=True,
                                                output_attentions=True)
            print("pre_layrnorm output:", tuple(x_in.shape),
                  "| equals hidden_states[0]:", torch.allclose(x_in, vision_out.hidden_states[0], atol=1e-5))
            for i, h in enumerate(vision_out.hidden_states):
                label = "input to layer 1" if i == 0 else f"after layer {i:2d}"
                print(f"hidden_states[{i:2d}] {label:17s} {tuple(h.shape)}")
            print("attentions per layer:", tuple(vision_out.attentions[0].shape), "(batch, heads, query token, key token)")
        '''),
        md(r'''
            ### 3.4 Pooling, projection, normalization

            * Take the **[CLS] token** (position 0) of the last layer -> (1, 768) and apply `post_layernorm`.
            * `visual_projection` (768 -> 512, no bias) maps it into the **shared image-text space**.
            * **L2-normalize** to length 1. CLIP was trained with cosine similarity, so only the *direction* of the
              vector carries meaning; with unit vectors, dot product = cosine similarity.
        '''),
        code(r'''
            with torch.no_grad():
                cls_final = vision_out.last_hidden_state[:, 0, :]
                print("[CLS] of last layer:     ", tuple(cls_final.shape))
                pooled = model.vision_model.post_layernorm(cls_final)
                print("post_layernorm (pooled): ", tuple(pooled.shape),
                      "| equals pooler_output:", torch.allclose(pooled, vision_out.pooler_output, atol=1e-5))
                image_proj = model.visual_projection(pooled)
                print("visual_projection:       ", tuple(image_proj.shape), f"norm = {image_proj.norm().item():.3f}")
                image_embedding = image_proj / image_proj.norm(dim=-1, keepdim=True)
                print("L2-normalized:           ", tuple(image_embedding.shape), f"norm = {image_embedding.norm().item():.3f}")

            same = np.allclose(image_embedding.cpu().numpy(), enc.encode_images([image]), atol=1e-5)
            print("Same as src.encoder.ClipEncoder.encode_images:", same)
        '''),
        md(r'''
            ## 4. Text path, step by step

            ### 4.1 Tokenization
            CLIP uses a byte-pair-encoding tokenizer (49,408 tokens). Every caption is wrapped in
            `<|startoftext|>` ... `<|endoftext|>` and padded to the fixed **context length of 77** (the model has only
            77 position embeddings, so longer text is truncated). The attention mask marks real tokens (1) vs padding (0).
        '''),
        code(r'''
            caption = row["caption_0"]
            tok = processor.tokenizer(caption, padding="max_length", max_length=config.CLIP_CONTEXT_LENGTH,
                                      truncation=True, return_tensors="pt")
            input_ids = tok["input_ids"].to(device)
            attention_mask = tok["attention_mask"].to(device)
            print("Caption:", caption)
            print("input_ids:", tuple(input_ids.shape), "| attention_mask:", tuple(attention_mask.shape))

            n_real = int(attention_mask.sum())
            tokens = processor.tokenizer.convert_ids_to_tokens(input_ids[0])
            display(pd.DataFrame({"token": tokens[: n_real + 3], "id": input_ids[0, : n_real + 3].tolist(),
                                  "mask": attention_mask[0, : n_real + 3].tolist()}).T)
            print(f"{n_real} real tokens + {config.CLIP_CONTEXT_LENGTH - n_real} padding tokens = {config.CLIP_CONTEXT_LENGTH}")
        '''),
        md(r'''
            ### 4.2 Transformer and end-of-text pooling

            Token embeddings (49408 x 512) + position embeddings (77 x 512) -> 12 transformer layers with a
            **causal mask** (each token sees only the tokens before it, as in GPT) -> final LayerNorm.

            **Why pool the end-of-text token?** Because of the causal mask, the `<|endoftext|>` token is the only
            position that has attended to *every* word of the caption, so its hidden state is used as the sentence
            representation (the counterpart of the image's [CLS] token). We find it as the first occurrence of the
            end-of-text id (this tokenizer also uses that id for padding).
        '''),
        code(r'''
            text_model = model.text_model
            with torch.no_grad():
                token_emb = text_model.embeddings.token_embedding(input_ids)
                pos_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
                pos_emb_text = text_model.embeddings.position_embedding(pos_ids)
                print("token embeddings:   ", tuple(token_emb.shape))
                print("position embeddings:", tuple(pos_emb_text.shape))
                text_out = text_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                print("hidden states:", len(text_out.hidden_states), "x", tuple(text_out.hidden_states[-1].shape))
                print("last_hidden_state (after final LayerNorm):", tuple(text_out.last_hidden_state.shape))

                eot_position = int((input_ids[0] == processor.tokenizer.eos_token_id).nonzero()[0])
                print("end-of-text token at position", eot_position, "->", tokens[eot_position])
                text_pooled = text_out.last_hidden_state[:, eot_position, :]
                print("pooled (EOT token):", tuple(text_pooled.shape),
                      "| equals pooler_output:", torch.allclose(text_pooled, text_out.pooler_output, atol=1e-5))
                text_proj = model.text_projection(text_pooled)
                print("text_projection:   ", tuple(text_proj.shape), f"norm = {text_proj.norm().item():.3f}")
                text_embedding = text_proj / text_proj.norm(dim=-1, keepdim=True)
                print("L2-normalized:     ", tuple(text_embedding.shape), f"norm = {text_embedding.norm().item():.3f}")

            same = np.allclose(text_embedding.cpu().numpy(), enc.encode_texts([caption]), atol=1e-4)
            print("Same as ClipEncoder.encode_texts (which pads only to the longest caption):", same)
            cosine = (image_embedding @ text_embedding.T).item()
            print(f"Cosine similarity between this image and its caption: {cosine:.4f}")
        '''),
        md(r'''
            ## 5. The learned temperature `logit_scale`

            CLIP stores `logit_scale = log(1/tau)` as a trainable scalar (initialized to log(1/0.07) and clipped so
            that exp(logit_scale) <= 100). Cosine similarities lie in [-1, 1] - in practice matched pairs are only
            around 0.3 and random pairs around 0.1-0.2. Multiplying by ~100 before the softmax turns these small
            differences into confident probabilities.
        '''),
        code(r'''
            raw = model.logit_scale.item()
            scale = model.logit_scale.exp().item()
            print(f"logit_scale parameter = {raw:.4f}")
            print(f"exp(logit_scale)      = {scale:.2f}   -> temperature tau = {1 / scale:.4f}")
            print(f"initial value         = {math.log(1 / 0.07):.4f} -> exp = {1 / 0.07:.2f}")
        '''),
        md(r'''
            ## 6. The contrastive (InfoNCE) loss on 8 matched pairs

            For a batch of N pairs, CLIP computes the N x N matrix of scaled cosine similarities
            `logits = scale * I @ T^T`. Row *i* should put its highest value on column *i* (the matching caption)
            and column *i* on row *i*. The loss is the average of two cross-entropies:

            $$\mathcal{L} = \tfrac{1}{2}\left[\mathrm{CE}(\text{logits}, y) + \mathrm{CE}(\text{logits}^\top, y)\right], \quad y = (0, 1, \dots, N-1)$$

            i.e. image->text and text->image classification over the batch. A random guess gives
            $\log N = \log 8 \approx 2.08$.
        '''),
        code(r'''
            batch = test_df.sample(8, random_state=config.SEED).reset_index(drop=True)
            batch_images = [Image.open(p).convert("RGB") for p in batch["abs_path"]]
            batch_captions = batch["caption_0"].tolist()
            img_emb = torch.from_numpy(enc.encode_images(batch_images))
            txt_emb = torch.from_numpy(enc.encode_texts(batch_captions))
            print("image embeddings:", tuple(img_emb.shape), "| text embeddings:", tuple(txt_emb.shape))

            fig, axes = plt.subplots(1, 8, figsize=(20, 3))
            for i, ax in enumerate(axes):
                ax.imshow(batch_images[i]); ax.axis("off"); ax.set_title(f"img {i}\n" + viz.wrap(batch_captions[i], 28), fontsize=7)
            fig.suptitle("The 8 matched image-caption pairs (caption i belongs to image i)")
            viz.save_figure(fig, "hood_batch_pairs")
            plt.show()
        '''),
        code(r'''
            def clip_contrastive_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, scale: float) -> tuple[float, float, float]:
                """Symmetric InfoNCE loss used to train CLIP. Pair i is (image_emb[i], text_emb[i])."""
                logits = scale * image_emb @ text_emb.T          # (N, N): row = image, column = caption
                labels = torch.arange(len(logits))               # the correct caption of image i is caption i
                loss_image_to_text = F.cross_entropy(logits, labels)
                loss_text_to_image = F.cross_entropy(logits.T, labels)
                return ((loss_image_to_text + loss_text_to_image) / 2).item(), loss_image_to_text.item(), loss_text_to_image.item()


            similarity = (img_emb @ txt_emb.T).numpy()
            loss, l_i2t, l_t2i = clip_contrastive_loss(img_emb, txt_emb, scale)
            accuracy = (similarity.argmax(axis=1) == np.arange(8)).mean() * 100
            print(f"Matched batch : loss = {loss:.4f}  (image->text {l_i2t:.4f}, text->image {l_t2i:.4f}), "
                  f"top-1 accuracy {accuracy:.0f}%   | chance level log(8) = {math.log(8):.4f}")

            fig = viz.plot_similarity_matrix(similarity, [f"img {i}" for i in range(8)], batch_captions,
                                             "Cosine similarity, matched batch (diagonal = correct pairs)")
            viz.save_figure(fig, "hood_similarity_matrix_matched")
            plt.show()
        '''),
        md(r'''
            ### 6.1 Shuffled batch
            Now we shift the captions by one position (`roll`), so caption *i* no longer describes image *i* -
            but the loss still treats the diagonal as "correct". The model's high similarities are now off the
            diagonal, the loss explodes, and accuracy drops to ~0%. Low loss therefore really means
            "matched pairs are more similar than all the mismatched ones in the batch".
        '''),
        code(r'''
            shuffled_txt = txt_emb.roll(shifts=1, dims=0)
            shuffled_captions = list(np.roll(batch_captions, 1))
            shuffled_similarity = (img_emb @ shuffled_txt.T).numpy()
            s_loss, s_i2t, s_t2i = clip_contrastive_loss(img_emb, shuffled_txt, scale)
            s_accuracy = (shuffled_similarity.argmax(axis=1) == np.arange(8)).mean() * 100
            print(f"Shuffled batch: loss = {s_loss:.4f}  (image->text {s_i2t:.4f}, text->image {s_t2i:.4f}), "
                  f"top-1 accuracy {s_accuracy:.0f}%")
            display(pd.DataFrame({"batch": ["matched", "shuffled", "chance (log 8)"],
                                  "InfoNCE loss": [loss, s_loss, math.log(8)]}).round(4))

            fig = viz.plot_similarity_matrix(shuffled_similarity, [f"img {i}" for i in range(8)], shuffled_captions,
                                             "Cosine similarity, shuffled captions (diagonal = WRONG pairs)")
            viz.save_figure(fig, "hood_similarity_matrix_shuffled")
            plt.show()
        '''),
        md(r'''
            ## 7. Attention of the [CLS] token over image patches

            In the last vision layer, row 0 of each attention matrix tells how much the [CLS] token reads from each
            of the 49 patches. We average over the 12 heads, reshape to the 7x7 grid, upsample to 224x224 and
            overlay it on the model's input crop. With 32-pixel patches the map is coarse, and raw attention is only
            a rough indication of what the model uses (it ignores the MLPs and the earlier layers).
        '''),
        code(r'''
            def cls_attention_map(pixels: torch.Tensor) -> np.ndarray:
                """Return the last-layer [CLS]->patch attention (mean over heads) upsampled to the input size."""
                with torch.no_grad():
                    out = model.vision_model(pixel_values=pixels, output_attentions=True)
                assert out.attentions is not None, "Load the model with attn_implementation='eager'."
                last = out.attentions[-1]                    # (1, heads, 50, 50)
                cls_to_patches = last[0, :, 0, 1:].mean(0)   # (49,)  skip the [CLS]->[CLS] entry
                grid = int(math.sqrt(cls_to_patches.numel()))
                attention = cls_to_patches.reshape(1, 1, grid, grid)
                attention = F.interpolate(attention, size=pixels.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                attention = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)
                return attention.cpu().numpy()


            examples = test_df.sample(5, random_state=7)
            shown, maps = [], []
            for path in examples["abs_path"]:
                pixels = processor.image_processor(images=Image.open(path).convert("RGB"), return_tensors="pt")["pixel_values"].to(device)
                shown.append(to_display(pixels))
                maps.append(cls_attention_map(pixels))
            fig = viz.plot_attention_overlays(shown, maps, examples["caption_0"].tolist())
            viz.save_figure(fig, "hood_cls_attention")
            plt.show()
        '''),
        md(r'''
            ## 8. t-SNE of the joint embedding space

            We project the image embeddings and caption embeddings of 300 test pairs to 2-D with t-SNE.
            If both modalities were perfectly mixed, each caption would sit next to its image. In practice CLIP shows a
            **modality gap** (Liang et al., 2022): images and texts occupy two separate regions (cones) of the sphere.
            Retrieval still works because only the *relative* order of similarities matters - for a text query all
            images are shifted by roughly the same gap.
        '''),
        code(r'''
            image_emb_test, _ = build_or_load_split_embeddings(enc, config.MAIN_MODEL, df, "test")
            pairs = test_df.sample(300, random_state=config.SEED)
            I = image_emb_test[pairs.index.to_numpy()]
            T = enc.encode_texts(pairs["caption_0"].tolist())

            tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=config.SEED)
            xy = tsne.fit_transform(np.concatenate([I, T]))
            fig = viz.plot_tsne(xy[: len(I)], xy[len(I):])
            viz.save_figure(fig, "hood_tsne_modalities")
            plt.show()
        '''),
        code(r'''
            def mean_offdiag(m: np.ndarray) -> float:
                """Mean of a square matrix without its diagonal."""
                return float((m.sum() - np.trace(m)) / (m.size - len(m)))


            gap_stats = pd.DataFrame({
                "quantity": ["cos(image, its caption)", "cos(image, other captions)", "cos(image, other images)",
                             "cos(caption, other captions)", "|| mean image - mean text ||"],
                "value": [float((I * T).sum(1).mean()), mean_offdiag(I @ T.T), mean_offdiag(I @ I.T),
                          mean_offdiag(T @ T.T), float(np.linalg.norm(I.mean(0) - T.mean(0)))],
            }).round(3)
            display(gap_stats)
            gap_stats.to_csv(config.RESULTS_DIR / "modality_gap_stats.csv", index=False)
        '''),
        md(r'''
            **Reading the numbers.** Images are much more similar to *other images* than to *their own caption*, and
            the same holds for texts. That is the modality gap seen in the t-SNE plot. Matched pairs are still more
            similar than mismatched image-caption pairs, which is all a ranking needs. This is also why absolute
            cosine scores in the app look low (about 0.25-0.35 for good matches).
        '''),
    ]


# --------------------------------------------------------------------------- #
# Notebook 03: evaluation
# --------------------------------------------------------------------------- #
def notebook_03() -> list[nbformat.NotebookNode]:
    """Cells of 03_evaluation.ipynb."""
    return [
        md(r'''
            # 03 - Evaluation

            Quantitative evaluation of zero-shot CLIP retrieval on the **Flickr8k test split** (1000 images,
            5000 captions), for **ViT-B/32** and **ViT-L/14**:

            1. Recall@1/5/10 and median rank, text->image and image->text
            2. Prompt-template ablation ("a photo of {caption}")
            3. Indexing time and query latency
            4. Failure analysis
            5. Custom test queries (manual Precision@5), including queries chosen to expose known CLIP weaknesses
        '''),
        SETUP_MD,
        SETUP_CODE,
        INSTALL_CODE,
        md(r'''
            ## 1. Data
            Embeddings are loaded from `outputs/embeddings/` when present (e.g. after notebook 01 in the same
            runtime or with `USE_DRIVE = True`), otherwise they are computed and cached.
        '''),
        code(r'''
            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            import torch

            from src import config, data, viz
            from src.encoder import ClipEncoder
            from src.evaluate import (KS, evaluate_model, find_failures, free_gpu_memory, measure_timing, metrics_row,
                                      precision_at_k_from_annotations, run_custom_queries, save_table, test_split_data,
                                      to_markdown)
            from src.index import ImageIndex, build_or_load_split_embeddings, load_dataset_index

            config.set_seed()
            DEVICE = config.get_device()
            BATCH_SIZE = config.DEFAULT_BATCH_SIZE if DEVICE.type == "cuda" else 16
            df = data.prepare_flickr8k()
            test_df, test_captions, caption_to_image = test_split_data(df)
            print(f"Test split: {len(test_df)} images, {len(test_captions)} captions, device {DEVICE}")
        '''),
        md(r'''
            ## 2. Metrics

            * **Text -> image Recall@K**: for each of the 5000 captions, rank the 1000 test images by cosine
              similarity. Recall@K = % of captions whose own image is in the top K.
            * **Image -> text Recall@K**: for each of the 1000 images, rank all 5000 captions. Recall@K = % of images
              with at least one of their 5 captions in the top K.
            * **Median rank (MedR)**: median position of the correct item (lower is better, 1 is perfect).
            * **Timing**: seconds to encode 1000 images (measured on 256 freshly encoded images and scaled),
              and mean latency of one text query (encode + similarity + top-10), as in the app.

            Implementation: `src/evaluate.py` (`text_to_image_ranks`, `image_to_text_ranks`, `recall_at_k`).
        '''),
        code(r'''
            timing_queries = test_captions["caption"].sample(50, random_state=config.SEED).tolist()


            def evaluate_and_time(encoder: ClipEncoder) -> tuple[dict, dict, np.ndarray, np.ndarray]:
                """Retrieval metrics + timing for one loaded encoder."""
                metrics, similarity, ranks = evaluate_model(encoder, df, batch_size=BATCH_SIZE)
                test_emb, _ = build_or_load_split_embeddings(encoder, encoder.model_id, df, "test", BATCH_SIZE)
                timing = measure_timing(encoder, test_df["abs_path"].tolist(), timing_queries,
                                        ImageIndex(test_emb, test_df["abs_path"].tolist()), batch_size=BATCH_SIZE)
                return metrics, timing, similarity, ranks
        '''),
        md(r'''
            ### 2.1 CLIP ViT-B/32
        '''),
        code(r'''
            encoder_b32 = ClipEncoder(config.MAIN_MODEL)
            metrics_b32, timing_b32, similarity_b32, ranks_b32 = evaluate_and_time(encoder_b32)
            pd.Series({**metrics_b32, **timing_b32}).round(2).to_frame("ViT-B/32").T
        '''),
        md(r'''
            ### 2.2 CLIP ViT-L/14
            Smaller patches (14 px -> 256 patches instead of 49), 24 vision layers, 768-d embeddings.
            We free its GPU memory afterwards.
        '''),
        code(r'''
            encoder_l14 = ClipEncoder(config.LARGE_MODEL)
            metrics_l14, timing_l14, _, _ = evaluate_and_time(encoder_l14)
            del encoder_l14
            free_gpu_memory()
            pd.Series({**metrics_l14, **timing_l14}).round(2).to_frame("ViT-L/14").T
        '''),
        md(r'''
            ## 3. Results table and chart
            Saved to `outputs/results/retrieval_results.csv` and `.md`. Paste the markdown into the README's
            *Results* section.
        '''),
        code(r'''
            results = pd.DataFrame([metrics_row(config.MAIN_MODEL, metrics_b32, timing_b32),
                                    metrics_row(config.LARGE_MODEL, metrics_l14, timing_l14)])
            csv_path, md_path = save_table(results, "retrieval_results")
            display(results)
            print(to_markdown(results))
            print("\nSaved:", csv_path, md_path)
        '''),
        code(r'''
            recall_columns = [f"T2I R@{k}" for k in KS] + [f"I2T R@{k}" for k in KS]
            fig = viz.plot_metrics_bar(results, recall_columns, "Zero-shot retrieval on Flickr8k test (1000 images, 5000 captions)")
            viz.save_figure(fig, "eval_recall_bar_chart")
            plt.show()
        '''),
        md(r'''
            ## 4. Timing
            The trade-off behind the model choice: ViT-L/14 is more accurate but slower to index and to query.
            Searching itself (one matrix-vector product) is negligible; the time is spent in the encoders.
        '''),
        code(r'''
            timing_table = results[["model", "index s / 1000 img", "query latency (ms)"]]
            save_table(timing_table, "timing")
            display(timing_table)
            print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
        '''),
        md(r'''
            ## 5. Ablation: raw captions vs. prompt template (ViT-B/32, text -> image)

            CLIP was trained on web alt-text; the paper reports that wrapping class names in a template such as
            "a photo of a {label}" helps zero-shot classification. Does it also help for full-sentence captions?
        '''),
        code(r'''
            metrics_prompt, _, _ = evaluate_model(encoder_b32, df, prompt_template=config.PROMPT_TEMPLATE, batch_size=BATCH_SIZE)
            ablation = pd.DataFrame([metrics_row(config.MAIN_MODEL, metrics_b32, label="raw caption"),
                                     metrics_row(config.MAIN_MODEL, metrics_prompt, label=f'"{config.PROMPT_TEMPLATE}"')])
            ablation = ablation[["model"] + [f"T2I R@{k}" for k in KS] + ["T2I MedR"]].rename(columns={"model": "text input"})
            save_table(ablation, "ablation_prompt_template")
            display(ablation)

            fig = viz.plot_metrics_bar(ablation.rename(columns={"text input": "model"}), [f"T2I R@{k}" for k in KS],
                                       "Prompt-template ablation (ViT-B/32, text -> image)")
            viz.save_figure(fig, "eval_ablation_prompt")
            plt.show()
        '''),
        md(r'''
            ## 6. Failure analysis
            10 random test captions whose correct image is **not** in the ViT-B/32 top 5. Each row shows the
            query, the top-3 retrieved images (red) and the correct image (green) with its rank.
            Typical causes: several images fit the caption equally well (Flickr8k has many dogs on grass),
            fine details (colour of a small object, counts), or a caption that describes an action CLIP cannot see.
        '''),
        code(r'''
            failure_rate = (ranks_b32 > 5).mean() * 100
            print(f"{failure_rate:.1f}% of test captions have the correct image outside the top 5")
            failures = find_failures(similarity_b32, ranks_b32, test_captions, test_df, k=5, n=10)
            fig = viz.plot_failure_cases(failures)
            viz.save_figure(fig, "eval_failure_cases")
            plt.show()
            pd.DataFrame([{"query": f["query"], "rank of correct image": f["rank"],
                           "top-1 retrieved caption": f["top_captions"][0]} for f in failures])
        '''),
        md(r'''
            ## 7. Custom test queries (real-world style)

            `test_queries.csv` holds about 20 queries in 8 categories. **Counting, spatial relations, negation and
            text-in-image** queries are included on purpose: CLIP is known to struggle with them because its
            contrastive training rewards matching *which things* appear, not *how many*, *where*, or *what is absent*.

            We search all 8000 images with ViT-B/32, save one top-5 figure per query, and write
            `outputs/results/custom_queries_results.csv` with an empty **`relevant (y/n)`** column.
        '''),
        code(r'''
            queries = pd.read_csv(config.TEST_QUERIES_PATH)
            display(queries)
            full_index = load_dataset_index(config.MAIN_MODEL, df, encoder_b32, batch_size=BATCH_SIZE)
            custom_results, custom_path = run_custom_queries(encoder_b32, full_index, df, queries, k=5)
            print("Results to annotate:", custom_path)
        '''),
        code(r'''
            for (query_id, category, query), group in custom_results.groupby(["query_id", "category", "query"], sort=False):
                fig = viz.plot_query_results(query, [str(config.FLICKR_DIR / p) for p in group["path"]], group["score"].tolist(),
                                             group["caption_0"].tolist(), title=f'[{category}] "{query}"')
                viz.save_figure(fig, f"custom_{query_id}")
                plt.close(fig)
            print(f"Saved {custom_results['query_id'].nunique()} figures to {config.FIGURES_DIR} (custom_*.png)")
        '''),
        code(r'''
            # Show a few of them here, one per weakness category
            for category in ["counting", "spatial", "negation", "text_in_image"]:
                group = custom_results[custom_results["category"] == category]
                first = group[group["query_id"] == group["query_id"].iloc[0]]
                viz.plot_query_results(first["query"].iloc[0], [str(config.FLICKR_DIR / p) for p in first["path"]],
                                       first["score"].tolist(), first["caption_0"].tolist(),
                                       title=f'[{category}] "{first["query"].iloc[0]}"')
                plt.show()
        '''),
        md(r'''
            ## 8. Precision@5 (after manual annotation)

            1. Download `outputs/results/custom_queries_results.csv`, open it in a spreadsheet.
            2. Look at each figure `outputs/figures/custom_qXX.png` and fill **`relevant (y/n)`** with `y` or `n`
               for every result row (agree on the rules within the group first).
            3. Upload the file back to the same place and run the next cell.

            Precision@5 = share of the 5 returned images that are relevant, averaged per category.
            (Re-running section 7 never overwrites a file that already contains annotations.)
        '''),
        code(r'''
            annotated_path = config.RESULTS_DIR / "custom_queries_results.csv"
            precision = precision_at_k_from_annotations(annotated_path)
            if precision is None:
                print("No annotations yet: fill the 'relevant (y/n)' column of", annotated_path, "and re-run this cell.")
            else:
                display(precision)
                save_table(precision.reset_index().rename(columns={"index": "category"}), "custom_queries_precision_at_5")
        '''),
        md(r'''
            ## 9. Summary
            All tables are in `outputs/results/` and all figures in `outputs/figures/`.
        '''),
        code(r'''
            print("Tables :", sorted(p.name for p in config.RESULTS_DIR.glob("*.csv")))
            print("Figures:", len(list(config.FIGURES_DIR.glob("*.png"))), "PNG files")
        '''),
    ]


def main() -> None:
    """Write all three notebooks."""
    for name, builder in [("01_data_index_and_demo.ipynb", notebook_01),
                          ("02_clip_under_the_hood.ipynb", notebook_02),
                          ("03_evaluation.ipynb", notebook_03)]:
        path = write_notebook(name, builder())
        print("wrote", path)


if __name__ == "__main__":
    main()
