"""Dataset download, loading and sampling (notebook Sections 2.2, 3 and 1.5)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASET_REPO, LANGS, SPLITS


def download_dataset(data_dir, langs=LANGS, splits=SPLITS, token=None):
    """Download the English and Japanese JSON Lines files of mteb/amazon_reviews_multi."""
    from huggingface_hub import hf_hub_download
    data_dir = Path(data_dir)
    for lang in langs:
        for split in splits:
            if not (data_dir / lang / f"{split}.jsonl").exists():
                hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename=f"{lang}/{split}.jsonl",
                                local_dir=data_dir, token=token)
    return data_dir


def normalise_columns(df, lang):
    """Give every file the same columns: id, text, label (0-4), stars (1-5)."""
    df = df.copy()
    if "text" not in df.columns:
        title = df["review_title"].fillna("") if "review_title" in df.columns else ""
        df["text"] = (title + "\n" + df["review_body"].fillna("")).str.strip()
    if "label" not in df.columns:
        df["label"] = df["stars"] - 1
    if "id" not in df.columns:
        df["id"] = df["review_id"] if "review_id" in df.columns else [f"{lang}_{i}" for i in range(len(df))]
    df = df[["id", "text", "label"]].copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df["stars"] = df["label"] + 1
    return df


def load_split(data_dir, lang, split):
    df = pd.read_json(Path(data_dir) / lang / f"{split}.jsonl", lines=True, dtype={"id": str})
    df = normalise_columns(df, lang)
    df["lang"], df["split"] = lang, split
    return df


def load_all(data_dir, langs=LANGS, splits=SPLITS):
    """All languages and splits in one DataFrame (420,000 rows for en + ja)."""
    return pd.concat([load_split(data_dir, lang, split) for lang in langs for split in splits], ignore_index=True)


def analysis_subsets(df_all, n_ja=5000, en_split="test", en_size=5000, seed=42):
    """Japanese test reviews to match, and the English candidate pool (Section 3.4)."""
    ja_src = df_all[(df_all["lang"] == "ja") & (df_all["split"] == "test")]
    en_src = df_all[(df_all["lang"] == "en") & (df_all["split"] == en_split)]
    ja_test = ja_src.sample(n=min(n_ja, len(ja_src)), random_state=seed).reset_index(drop=True)
    en_pool = en_src.sample(n=min(en_size, len(en_src)), random_state=seed).reset_index(drop=True)
    return ja_test, en_pool


def stars_to_sentiment(stars):
    """1-2 stars -> 0 (negative), 3 -> 1 (neutral), 4-5 -> 2 (positive)."""
    stars = np.asarray(stars)
    return np.where(stars <= 2, 0, np.where(stars == 3, 1, 2))


def stratified_sample(df, n, seed=42):
    """Equal number of reviews for every star rating, shuffled."""
    per_star = max(1, n // df["stars"].nunique())
    parts = [g.sample(min(len(g), per_star), random_state=seed) for _, g in df.groupby("stars")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
