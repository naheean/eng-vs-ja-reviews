# Do Similar Reviews Get Similar Ratings Across Languages?

**A cross-lingual study of English and Japanese Amazon reviews with `BAAI/bge-reranker-v2-m3`**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naheean/eng-vs-ja-reviews/blob/main/notebooks/en-vs-jp-review.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/naheean/eng-vs-ja-reviews/blob/main/notebooks/en-vs-jp-review.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Course project #19 — *Product Review Classification* · Programming for AI and Data Science

---

## Overview

Online marketplaces rank products with star ratings written by customers in many languages. If customers
writing in different languages give **different star ratings to reviews that say similar things**, ratings
from different markets are not directly comparable.

**Research question:** For reviews with similar content, do Japanese-language and English-language Amazon
reviews carry different star ratings?

- **H₀:** for matched pairs of similar reviews, the rating difference (Japanese − English) is centred on 0.
- **H₁:** the rating difference is not centred on 0.

The project also compares the main model with two general-purpose LLMs on sentiment classification and
fine-tunes the main model.

## Key results

| Finding | Result |
|---|---|
| Similar pairs (similarity ≥ 0.70) | **1,035** of 5,000 Japanese reviews (20.7%) |
| Mean rating difference (JA − EN) | **−0.01 stars**, 95% bootstrap CI −0.08 to +0.06 |
| Same rating / Japanese lower / Japanese higher | 44.4% / 29.1% / 26.5% |
| Wilcoxon signed-rank test | p = 0.2646 → **H₀ not rejected** |
| Sign test | p = 0.2782 |
| Robustness (thresholds 0.6–0.9) | no significant difference (p 0.11–0.66); only the loosest threshold 0.5 shows a small shift (−0.05 stars, p = 0.017) |

**Conclusion:** when review content is similar, Japanese and English star ratings align closely; there is no
consistent cross-lingual rating bias in this data.

### Sentiment classification (negative / neutral / positive, 1,000 test reviews per language)

| Model | English macro-F1 | Japanese macro-F1 |
|---|---|---|
| `bge-reranker-v2-m3` zero-shot (best label set, `EN-2`) | 0.623 | 0.590 |
| `Qwen2.5-3B-Instruct` zero-shot | 0.553 | 0.547 |
| **`bge-reranker-v2-m3` fine-tuned** (10,000 English train reviews, 1 epoch) | **0.759** | **0.727** |

Fine-tuning raised macro-F1 from 0.54 → 0.76 (English) and 0.52 → 0.73 (Japanese), both measured with the
same `EN-1` label sentences. The model saw **no Japanese reviews** during training, so the Japanese gain is
cross-lingual transfer.

> `Llama-3.2-3B-Instruct` is supported by the notebook but was skipped in the final run, because it is a
> gated model and no Hugging Face token was set. Add `HF_TOKEN` (see [How to run](#how-to-run)) to include it.

<p align="center">
  <img src="figures/05_rating_difference.png" width="48%" alt="Rating difference between similar reviews">
  <img src="figures/11_all_models_macro_f1.png" width="48%" alt="Macro-F1 of all models">
</p>

## Method

| Step | Model | What happens |
|---|---|---|
| 1. Data | — | English and Japanese reviews from `mteb/amazon_reviews_multi` (200k train / 5k validation / 5k test per language) |
| 2. Translation (display only) | `Helsinki-NLP/opus-mt-ja-en` | Japanese reviews translated for readers of the tables. **Not used in any analysis.** |
| 3. Shortlist | `BAAI/bge-m3` (helper) | Each review becomes a vector; the 10 closest English reviews are kept for every Japanese review (50,000 pairs instead of 25 million) |
| 4. Match | `BAAI/bge-reranker-v2-m3` (**main model**) | Scores each shortlisted pair (0–1); the best English review is the match; pairs ≥ 0.70 count as similar |
| 5. Test | — | Wilcoxon signed-rank test, sign test and bootstrap CI on the rating differences, repeated for thresholds 0.5–0.9 |
| 6. Compare | reranker vs `Qwen2.5-3B-Instruct` (and `Llama-3.2-3B-Instruct`) | Zero-shot sentiment classification on the same test reviews; reranker label sentences chosen on the validation split |
| 7. Fine-tune | `BAAI/bge-reranker-v2-m3` | Sentiment as a pair task: (label sentence, review) → 1 if correct, else 0; BCE loss, AdamW, fp16 |

## Repository structure

```
eng-vs-ja-reviews/
├── notebooks/
│   └── en-vs-jp-review.ipynb    # main deliverable — full analysis with outputs (Sections 0–11)
├── src/review_ratings/          # the notebook's functions as an importable package
│   ├── config.py                #   default settings, model and dataset names
│   ├── data.py                  #   download, loading, stratified sampling, star → sentiment
│   ├── models.py                #   model download/loading, embeddings, reranker scores
│   ├── matching.py              #   shortlist, pair scoring, best matches, threshold
│   ├── stats_tests.py           #   Wilcoxon / sign test / bootstrap CI, robustness table
│   ├── classification.py        #   label sets, reranker and LLM zero-shot classifiers
│   ├── finetune.py              #   training pairs and fine-tuning loop
│   └── utils.py                 #   progress printing, caching, GPU helpers
├── tests/test_core.py           # CPU-only unit tests (no model download needed)
├── figures/                     # charts exported from the notebook
├── results/                     # CSV outputs of the notebook (see results/README.md)
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

The notebook is **self-contained**, so it runs on Kaggle or Colab without cloning this repository.
`src/review_ratings` contains the same functions with settings passed as arguments, for reuse and testing.

## How to run

**Hardware:** a GPU with ≥ 15 GB memory (a free Kaggle or Colab **T4** is enough). The full run takes about
45–60 minutes, most of it fine-tuning (~23 min) and model scoring (~5 min); downloads are ~18 GB.

### Kaggle (recommended)
1. Open the notebook with the **Open in Kaggle** badge above, or upload `notebooks/en-vs-jp-review.ipynb`.
2. Settings → **Accelerator: GPU T4**, **Internet: on**.
3. *(Optional, for Llama 3.2)* accept the license on the
   [model page](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), then Add-ons → Secrets → add `HF_TOKEN`.
4. **Run all.** Use *Save Version → Save & Run All* to keep the results and the fine-tuned model.

### Google Colab
Open with the **Open in Colab** badge, choose *Runtime → Change runtime type → T4 GPU* and run all cells.
Results are saved to `review_project/` in the working folder.

### Local
```bash
git clone https://github.com/naheean/eng-vs-ja-reviews.git
cd eng-vs-ja-reviews
pip install -r requirements.txt
jupyter notebook notebooks/en-vs-jp-review.ipynb
```

### Settings
All adjustable values are in **one cell (Section 1.3)**: number of reviews, `TOP_K_CANDIDATES` (10),
`SIM_THRESHOLD` (0.70), evaluation sizes, fine-tuning language / size / epochs / learning rate, and switches
to turn translation, the LLM comparison or fine-tuning off. Results are cached under names that include the
settings, so changed settings are recomputed and unchanged ones are reused.

### Tests
```bash
pip install -e . pytest
pytest
```

## Notebook contents

| # | Section |
|---|---|
| 0 | Project overview — background, research question, hypotheses, models, dataset |
| 1 | Setup & settings |
| 2 | Download models & data |
| 3 | Load the dataset |
| 4 | Exploratory data analysis — rating distribution, review length in characters and tokens |
| 5 | Japanese → English translation (display only) |
| 6 | Cross-lingual review matching |
| 7 | Do similar reviews get different ratings? — statistical tests and robustness |
| 8 | Try your own review |
| 9 | Model comparison: reranker vs Llama 3.2 vs Qwen2.5 |
| 10 | Fine-tuning the main model |
| 11 | Conclusion, limitations, references |

## Limitations

- **Similarity proxy:** the reranker was trained for search, not for judging whether two reviews say the same
  thing, and its scores are not calibrated, so the 0.70 threshold is a judgement call (checked at 0.5–0.9).
- **Not parallel data:** English and Japanese reviews come from different customers and usually different
  products; one English review can match several Japanese reviews (488 distinct English reviews in 1,035 pairs).
- **Balanced dataset:** exactly 20% of reviews per star rating in each language, so overall rating levels
  cannot be compared.
- **Scope:** Amazon verified purchases from 2015–2019; review language is not the same as country or culture.
- **Models:** small 3B LLMs with one English prompt; fine-tuning used one run, one epoch and no hyperparameter
  search. Translations are display-only and may be inaccurate.

## Data and model licenses

| Resource | License / terms |
|---|---|
| [`mteb/amazon_reviews_multi`](https://huggingface.co/datasets/mteb/amazon_reviews_multi) | Non-commercial academic research only (Multilingual Amazon Reviews Corpus) |
| [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3), [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | Apache-2.0 / MIT |
| [`Helsinki-NLP/opus-mt-ja-en`](https://huggingface.co/Helsinki-NLP/opus-mt-ja-en) | Apache-2.0 |
| [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Qwen Research License |
| [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Llama 3.2 Community License (gated) |

The code in this repository is released under the [MIT License](LICENSE). No dataset files or model weights
are stored in the repository; the notebook downloads them.

## References

- Keung, P., Lu, Y., Szarvas, G., & Smith, N. A. (2020). *The Multilingual Amazon Reviews Corpus.* EMNLP 2020.
- Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). *BGE M3-Embedding: Multi-Lingual,
  Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.* arXiv:2402.03216.
- Tiedemann, J., & Thottingal, S. (2020). *OPUS-MT — Building open translation services for the World.* EAMT 2020.
- Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
- Meta (2024). *Llama-3.2-3B-Instruct* model card.
