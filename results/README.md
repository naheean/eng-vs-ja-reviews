# Results

The notebook writes these files to `outputs/` (on Kaggle: `/kaggle/working/outputs`).
Copy them here after a run so the repository holds the final results.

| File | Contents | Size (final run) |
|---|---|---|
| `all_best_matches.csv` | Best English match for each of the 5,000 Japanese reviews, with both star ratings, similarity score and the display-only translation | ~4.0 MB |
| `matched_reviews.csv` | The 1,035 pairs with similarity ≥ 0.70, used for the hypothesis test | ~0.7 MB |
| `rating_test_by_threshold.csv` | Wilcoxon / sign test / bootstrap CI at thresholds 0.5–0.9 | <1 KB |
| `model_comparison.csv` | Accuracy and macro-F1 of every model on the 1,000-review test sets | <1 KB |
| `finetuning_before_after.csv` | Reranker macro-F1 and accuracy before and after fine-tuning | <1 KB |

All CSV files are UTF-8 with BOM (`utf-8-sig`), so the Japanese text opens correctly in Excel.

Not included (too large for Git; recreated by the notebook): the downloaded models (~18 GB),
the raw dataset, cached embeddings/scores (`cache/`) and the fine-tuned model (`finetuned/`, ~1.1 GB).
