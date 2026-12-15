"""Two-step cross-lingual matching (notebook Section 6).

Step A: bge-m3 vectors shortlist the `top_k` closest English reviews for each Japanese review.
Step B: bge-reranker-v2-m3 scores every shortlisted pair; the best-scoring English review is the match.
"""
import numpy as np
import pandas as pd

from .models import rerank_scores


def shortlist(query_vecs, pool_vecs, k, chunk=1024):
    """Indices and cosine similarities of the k closest pool vectors for each query (best first).

    Vectors must already be normalised to length 1, so the dot product is the cosine similarity.
    Pure NumPy, so it runs anywhere; the notebook does the same on the GPU with torch.topk.
    """
    query_vecs, pool_vecs = np.asarray(query_vecs, np.float32), np.asarray(pool_vecs, np.float32)
    k = min(k, len(pool_vecs))
    all_idx, all_sim = [], []
    for start in range(0, len(query_vecs), chunk):
        sims = query_vecs[start:start + chunk] @ pool_vecs.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        top_sim = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-top_sim, axis=1)
        all_idx.append(np.take_along_axis(top, order, axis=1))
        all_sim.append(np.take_along_axis(top_sim, order, axis=1))
    return np.vstack(all_idx), np.vstack(all_sim)


def score_candidates(tok, model, ja_texts, en_texts, cand_idx, device, batch_size=32, max_length=512):
    """Main-model score for every shortlisted (Japanese, English) pair, shape = cand_idx.shape."""
    k = cand_idx.shape[1]
    queries = np.repeat(np.asarray(ja_texts, dtype=object), k).tolist()
    passages = np.asarray(en_texts, dtype=object)[cand_idx.ravel()].tolist()
    scores = rerank_scores(tok, model, queries, passages, device, batch_size, max_length,
                           label="Main model scoring pairs")
    return scores.reshape(cand_idx.shape)


def best_matches(ja_test, en_pool, cand_idx, cand_scores):
    """One row per Japanese review with its best English match (all_best_matches.csv)."""
    best = cand_scores.argmax(axis=1)
    rows = np.arange(len(ja_test))
    best_en = en_pool.iloc[cand_idx[rows, best]].reset_index(drop=True)
    out = pd.DataFrame({
        "ja_id": ja_test["id"],
        "ja_review": ja_test["text"],
        "ja_review_translation_display_only": ja_test.get("translation", pd.Series([""] * len(ja_test))),
        "ja_stars": ja_test["stars"],
        "en_id": best_en["id"],
        "en_review": best_en["text"],
        "en_stars": best_en["stars"],
        "similarity_score": cand_scores[rows, best].round(4),
        "shortlist_rank": best + 1,
    })
    out["rating_diff_ja_minus_en"] = out["ja_stars"] - out["en_stars"]
    return out


def similar_pairs(all_matches, threshold):
    """Pairs whose similarity passes the threshold (matched_reviews.csv)."""
    return (all_matches[all_matches["similarity_score"] >= threshold]
            .sort_values("similarity_score", ascending=False).reset_index(drop=True))
