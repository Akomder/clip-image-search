# CLIP Image Search: Text-Based Image Retrieval with a Vision-Language Model

Course project for *Exploring and applying Vision-Language Models (VLMs)*.

* **Model studied:** CLIP (Radford et al., 2021), used zero-shot (no fine-tuning).
* **Application:** search a collection of photos with a natural-language description, e.g.
  *"a person riding a bicycle in a park"*.
* **Data:** Flickr8k (8000 photos, 5 human captions each).
* **Interface:** a Gradio web app with 5 tabs, launchable from Google Colab with a public link.

## How it works (one paragraph)

CLIP has an image encoder and a text encoder trained together on 400M image-caption pairs, so that a photo
and a sentence describing it end up close together in one shared 512-dimensional space. We encode every
image **once** and store the L2-normalized vectors (the *index*). At query time we encode the text, compute
its cosine similarity with every image vector (one matrix-vector product, because the vectors have length 1)
and return the images with the highest scores.

```
             offline (once)                               online (per query, ~10 ms on GPU)
 8000 images -> CLIP image encoder -> normalize -> index.npy
                                                       |
 "a dog running on the beach" -> CLIP text encoder -> normalize -> cosine with every row -> top-K images
```

## Project structure

```
clip-image-search/
  README.md
  requirements.txt
  app.py                    Gradio app (5 tabs)
  test_queries.csv          21 custom queries in 8 categories (for manual Precision@5)
  src/
    config.py               paths, model names, constants, device/seed helpers
    data.py                 Flickr8k download + on-disk cache, metadata, dataset statistics, safe image loading
    encoder.py              ClipEncoder (batched, fp16 on GPU, L2-normalized), MultilingualTextEncoder
    index.py                embedding cache (.npy), ImageIndex with cosine top-K search
    evaluate.py             Recall@K, median rank, timing, failure analysis, custom queries, Vietnamese check
    viz.py                  every figure (saved at 150 dpi)
  notebooks/
    01_data_index_and_demo.ipynb   install -> data -> dataset description -> build index -> launch app
    02_clip_under_the_hood.ipynb   CLIP internals: shapes, pooling, logit_scale, InfoNCE loss, attention, t-SNE
    03_evaluation.ipynb            Recall@K for ViT-B/32 and ViT-L/14, ablation, timing, failures, custom queries
  tools/
    make_notebooks.py       regenerates the three notebooks with nbformat
  outputs/                  created at run time
    embeddings/             {model}_{split}.npy, {model}_test_captions.npy, ...
    figures/                all PNG figures
    results/                CSV and markdown tables
  data/flickr8k/            created at run time: images/ and metadata.csv
```

## Setup

### Google Colab (recommended)

1. Get the project into Colab, using either option:
   * **From GitHub:** open a notebook via *File > Open notebook > GitHub*, and set `REPO_URL` in the notebook's
     first code cell to your repository URL. The cell clones the repository.
   * **As a zip:** zip the `clip-image-search` folder, open the notebook via *File > Upload notebook*, and drag
     `clip-image-search.zip` into the Files panel (into `/content`). The first code cell unzips it.
2. Choose *Runtime > Change runtime type > T4 GPU*.
3. Run the notebook top to bottom (*Runtime > Run all*). The setup cell finds the project and installs
   `requirements.txt`. It keeps Colab's preinstalled PyTorch.

Each Colab notebook runs on its own machine. Notebooks 02 and 03 therefore download the data again (a few minutes)
and recompute any embeddings that are not cached. To share one cache between all notebooks and keep it after a runtime
reset, set `USE_DRIVE = True` in the setup cell. `data/` and `outputs/` then go to
`MyDrive/clip-image-search-cache/`.

### Local machine

```bash
cd clip-image-search
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build from pytorch.org
pip install -r requirements.txt
jupyter notebook notebooks/          # or: python app.py
```

Everything runs on CPU too. The code automatically uses fp32 and smaller batches there. Building the ViT-B/32 index
for 8000 images then takes several minutes instead of about 1 minute.

## How to run

| What | How | Produces |
|---|---|---|
| Data, dataset description, index, demo | `notebooks/01_data_index_and_demo.ipynb` | `data/flickr8k/`, `outputs/embeddings/*.npy`, `outputs/figures/data_*.png`, `demo_*.png`, public Gradio link |
| CLIP internals | `notebooks/02_clip_under_the_hood.ipynb` | `outputs/figures/hood_*.png`, `outputs/results/modality_gap_stats.csv` |
| Evaluation | `notebooks/03_evaluation.ipynb` (or `python -m src.evaluate`) | `outputs/results/*.csv/.md`, `outputs/figures/eval_*.png`, `custom_*.png` |
| App only | `python app.py --share` (add `--vietnamese` to enable tab 5 at startup) | Gradio link |
| Regenerate notebooks | `python tools/make_notebooks.py` | `notebooks/*.ipynb` |

At startup the app **loads the cached embeddings**. It encodes images only when the ViT-B/32 cache is missing, and
then saves the result. ViT-L/14 appears in the model dropdown only when notebook 01 (section 5) has built its index.

### App tabs

1. **Text → Image search:** query box, top-K slider (1-20), model dropdown, 8 clickable example queries. The result
   gallery shows each image with its cosine score and one ground-truth caption, plus the search latency.
2. **Image → Image search:** upload a photo and find visually and semantically similar indexed images. This works
   because images and texts share one embedding space.
3. **Search your own photos:** upload images or a `.zip`. They are encoded into a temporary in-memory index that you
   can search by text. Non-image files are skipped and listed. This tab is for the real-world test samples.
4. **How CLIP scores:** one image and several candidate captions. The tab shows a bar chart of
   `softmax(logit_scale × cosine)` and the raw cosines. This is CLIP's contrastive matching, live.
5. **Vietnamese queries (optional):** click *Enable* to load `clip-ViT-B-32-multilingual-v1`. The app first runs a
   compatibility check: Vietnamese queries must retrieve overlapping top-5 images with their English translations.
   If the check fails, the tab stays disabled and shows the reason.

## Dataset

**Flickr8k** (Hodosh, Young & Hockenmaier, 2013), loaded from the Hugging Face mirror
[`jxie/flickr8k`](https://huggingface.co/datasets/jxie/flickr8k) (about 1 GB of parquet files; the saved JPEGs take about 770 MB). Each record holds a Flickr photo
(mostly people and dogs in everyday scenes) and five captions written independently by crowd workers. The loader
checks the schema (`image`, `caption_0` … `caption_4`; splits `train`/`validation`/`test`) and stops with a clear
error if it differs.

| split | images | captions | use in this project |
|---|---|---|---|
| train | 6000 | 30000 | part of the demo search collection |
| validation | 1000 | 5000 | part of the demo search collection |
| test | 1000 | 5000 | demo collection **and** quantitative evaluation |
| **total** | **8000** | **40000** | |

We never train, so the "train" split is only used as extra photos to search. Notebook 01 also produces a
caption-length histogram, the most frequent words and a sample grid (`outputs/figures/data_*.png`).

## Evaluation protocol

* **Text→image Recall@K:** each of the 5000 test captions ranks the 1000 test images. A caption is a hit if its own
  image is in the top K.
* **Image→text Recall@K:** each of the 1000 test images ranks all 5000 captions. An image is a hit if at least one of
  its 5 captions is in the top K.
* **Median rank**, **indexing time per 1000 images** and **mean query latency**.
* **Ablation:** raw captions vs. `"a photo of {caption}"` (ViT-B/32, text→image).
* **Failure analysis:** 10 captions whose image was not in the top 5, with the top-3 retrieved images.
* **Custom queries:** `test_queries.csv` covers objects, colours, actions, scenes, and also **counting, spatial
  relations, negation and text in images**, which were chosen to expose known CLIP weaknesses. Annotate
  `outputs/results/custom_queries_results.csv` by hand (`relevant (y/n)`), then rerun the last cells of notebook 03
  for Precision@5 per category.

## Results

Notebook 03 writes the main table to `outputs/results/retrieval_results.md`. It also prints the table, and
`outputs/results/ablation_prompt_template.md` and `custom_queries_precision_at_5.md` hold the other tables.
To fill in this section:

1. Run `notebooks/03_evaluation.ipynb` on a T4 GPU.
2. Open `outputs/results/retrieval_results.md` and paste its content below, replacing the empty table.
3. Do the same for the ablation and the Precision@5 tables, and add the figure `outputs/figures/eval_recall_bar_chart.png`.
4. Note the GPU used: the timing columns depend on the hardware.

| model | T2I R@1 | T2I R@5 | T2I R@10 | T2I MedR | I2T R@1 | I2T R@5 | I2T R@10 | I2T MedR | index s / 1000 img | query latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT-B/32 | | | | | | | | | | |
| ViT-L/14 | | | | | | | | | | |

## Known limitations

* **Zero-shot only:** no fine-tuning on Flickr8k, so the numbers are lower than those of fine-tuned retrieval models.
* **Compositional queries:** CLIP is weak at counting ("three dogs"), spatial relations ("left of"), negation
  ("no people") and reading text in images. The custom query set demonstrates this on purpose.
* **Small, biased collection:** 8000 photos, mostly dogs and people outdoors. Queries outside this domain ("a
  laptop", "a cat") cannot return truly relevant images. The system always returns the *closest* images, even when
  nothing is relevant. It has no "no result" threshold.
* **Low absolute scores:** because of CLIP's modality gap, good matches typically have a cosine of only about
  0.25-0.35. Scores are meaningful for ranking, not as probabilities.
* **Captions as ground truth:** each test caption has exactly one "correct" image, but other images often fit it
  equally well. Recall@K therefore underestimates perceived quality. This is why we also report manual Precision@5.
* **Brute-force search:** exact search over all vectors is fine for thousands of images. Millions would need an
  approximate nearest-neighbour index (e.g. FAISS).
* **Vietnamese queries** rely on a distilled multilingual text encoder that only approximates CLIP's text space.
  The app verifies it at runtime and disables the feature if the check fails.
* **Colab:** files in `/content` and the public Gradio link disappear when the runtime stops (the link also expires
  after 72 h).

## References

* Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P.,
  Clark, J., Krueger, G., & Sutskever, I. (2021). Learning Transferable Visual Models From Natural Language
  Supervision. *Proceedings of the 38th International Conference on Machine Learning (ICML)*, PMLR 139, 8748–8763.
  arXiv:2103.00020.
* Hodosh, M., Young, P., & Hockenmaier, J. (2013). Framing Image Description as a Ranking Task: Data, Models and
  Evaluation Metrics. *Journal of Artificial Intelligence Research*, 47, 853–899.
* `jxie/flickr8k`, Hugging Face Hub mirror of Flickr8k: https://huggingface.co/datasets/jxie/flickr8k
* Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., et al. (2020). Transformers:
  State-of-the-Art Natural Language Processing. *Proceedings of EMNLP 2020: System Demonstrations*, 38–45.
* Abid, A., Abdalla, A., Abid, A., Khan, D., Alfozan, A., & Zou, J. (2019). Gradio: Hassle-Free Sharing and
  Testing of ML Models in the Wild. arXiv:1906.02569.
* Reimers, N., & Gurevych, I. (2020). Making Monolingual Sentence Embeddings Multilingual using Knowledge
  Distillation. *Proceedings of EMNLP 2020*, 4512–4525. arXiv:2004.09813. Used for the optional Vietnamese queries.
* Liang, W., Zhang, Y., Kwon, Y., Yeung, S., & Zou, J. (2022). Mind the Gap: Understanding the Modality Gap in
  Multi-modal Contrastive Representation Learning. *Advances in Neural Information Processing Systems 35
  (NeurIPS)*. Cited in notebook 02 for the modality gap.
