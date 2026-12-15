"""CPU-only tests for the parts of the pipeline that need no model download."""
import numpy as np
import pandas as pd
import pytest

from review_ratings.classification import LABEL_SETS, parse_label, scores
from review_ratings.data import normalise_columns, stars_to_sentiment, stratified_sample
from review_ratings.finetune import build_training_pairs
from review_ratings.matching import best_matches, shortlist, similar_pairs
from review_ratings.stats_tests import rating_tests, robustness_table, verdict


def test_stars_to_sentiment():
    assert stars_to_sentiment([1, 2, 3, 4, 5]).tolist() == [0, 0, 1, 2, 2]


def test_normalise_columns_old_format():
    raw = pd.DataFrame({"review_id": ["a"], "review_title": ["Great"], "review_body": ["Works well"], "stars": [5]})
    df = normalise_columns(raw, "en")
    assert df.loc[0, "text"] == "Great\nWorks well"
    assert df.loc[0, "label"] == 4 and df.loc[0, "stars"] == 5


def test_stratified_sample_is_balanced():
    df = pd.DataFrame({"stars": np.repeat([1, 2, 3, 4, 5], 50), "text": "x"})
    out = stratified_sample(df, 100, seed=0)
    assert len(out) == 100
    assert out["stars"].value_counts().eq(20).all()


def test_shortlist_finds_nearest_vectors():
    rng = np.random.default_rng(0)
    pool = rng.normal(size=(50, 8)).astype(np.float32)
    pool /= np.linalg.norm(pool, axis=1, keepdims=True)
    idx, sim = shortlist(pool[:5], pool, k=3)
    assert idx.shape == (5, 3)
    assert idx[:, 0].tolist() == [0, 1, 2, 3, 4]          # each vector is closest to itself
    assert np.all(np.diff(sim, axis=1) <= 1e-6)            # sorted best first


def test_best_matches_and_threshold():
    ja = pd.DataFrame({"id": ["j1", "j2"], "text": ["a", "b"], "stars": [2, 5]})
    en = pd.DataFrame({"id": ["e1", "e2", "e3"], "text": ["x", "y", "z"], "stars": [4, 5, 1]})
    cand_idx = np.array([[0, 2], [1, 0]])
    cand_scores = np.array([[0.2, 0.9], [0.8, 0.1]])
    m = best_matches(ja, en, cand_idx, cand_scores)
    assert m["en_id"].tolist() == ["e3", "e2"]
    assert m["rating_diff_ja_minus_en"].tolist() == [1, 0]
    assert len(similar_pairs(m, 0.85)) == 1


def test_rating_tests_no_difference():
    d = np.array([-1, 1] * 50 + [0] * 20)
    r = rating_tests(d, n_boot=500)
    assert r["pairs"] == 120 and r["pairs with different ratings"] == 100
    assert r["mean difference"] == 0
    assert r["Wilcoxon p-value"] > 0.9
    assert r["95% CI low"] <= 0 <= r["95% CI high"]
    assert verdict(r).startswith("Do not reject H0")


def test_rating_tests_clear_difference():
    d = np.array([-1] * 80 + [1] * 10)
    r = rating_tests(d, n_boot=500)
    assert r["Wilcoxon p-value"] < 0.001
    assert verdict(r).startswith("Reject H0") and "lower" in verdict(r)


def test_rating_tests_too_few_pairs():
    r = rating_tests(np.array([0, 0, 1, -1]), n_boot=100)
    assert np.isnan(r["Wilcoxon p-value"])


def test_robustness_table_skips_small_groups():
    m = pd.DataFrame({"similarity_score": np.linspace(0, 1, 100), "rating_diff_ja_minus_en": np.tile([-1, 0, 1, 1], 25)})
    t = robustness_table(m, [0.5, 0.9], n_boot=100)
    assert t["threshold"].tolist() == [0.5]                # only 10 pairs at 0.9 (< 20)


@pytest.mark.parametrize("answer,expected", [
    ("Positive", 2), (" negative.", 0), ("neutral", 1), ("I think it is positive, not negative", 2), ("unsure", -1),
])
def test_parse_label(answer, expected):
    assert parse_label(answer) == expected


def test_scores_counts_unanswered():
    s = scores([0, 1, 2, 2], [0, 1, 2, -1])
    assert s["accuracy"] == 0.75 and s["unanswered (%)"] == 25


def test_build_training_pairs():
    q, p, y = build_training_pairs(["bad", "good"], [1, 5], LABEL_SETS["EN-1"])
    assert len(q) == len(p) == len(y) == 6
    assert y.tolist() == [1, 0, 0, 0, 0, 1]
    assert p[:3] == ["bad"] * 3
