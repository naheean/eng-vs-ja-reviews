# Results

All numbers come from the final run of `notebook/project.ipynb` (T4 GPU, `RANDOM_SEED = 42`).

| File | Contents |
|---|---|
| `evaluation.csv` | Sentiment classification (negative / neutral / positive) on 1,000 test reviews per language: accuracy and macro-F1 of the reranker (zero-shot, before and after fine-tuning) and Qwen2.5-3B-Instruct |
| `hypothesis_tests.csv` | Rating difference (Japanese − English) of similar pairs: number of pairs, mean difference, Wilcoxon and sign test p-values, bootstrap 95% CI, decision on H₀, for the primary threshold 0.70 and thresholds 0.5–0.9 |
| `figures/` | The 11 charts from the notebook (EDA, similarity scores, rating differences, model comparison, fine-tuning) |

The primary 0.70 row uses 5,000 bootstrap samples (notebook Section 7.3); the threshold rows use 2,000
(Section 7.4), so their confidence intervals differ slightly in the third decimal.
`Llama-3.2-3B-Instruct` is not in `evaluation.csv` because it was skipped in this run (gated model, no token set).

### Files the notebook also writes (not stored here)

| File | Contents |
|---|---|
| `all_best_matches.csv` | Best English match for each of the 5,000 Japanese reviews (~4 MB) |
| `matched_reviews.csv` | The 1,035 similar pairs with both reviews, both star ratings and the display-only translation |
| `model_comparison.csv`, `finetuning_before_after.csv`, `rating_test_by_threshold.csv` | The notebook's own copies of the tables above |

They are recreated in `outputs/` (Kaggle: `/kaggle/working/outputs`) whenever the notebook runs. Models
(~18 GB), the raw dataset, caches and the fine-tuned model (~1.1 GB) are not stored in Git.
