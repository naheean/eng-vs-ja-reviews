"""Model download/loading, embeddings and reranker scores (notebook Sections 2.3 and 6.2)."""
import time
from pathlib import Path

import numpy as np

from .config import MODEL_REPOS
from .utils import Progress, dtype_kwargs


def download_models(model_dir, keys=None, token=None, input_paths=None):
    """Download each model once (or use a local copy that has a config.json). Returns {key: path}."""
    from huggingface_hub import snapshot_download
    model_dir, input_paths = Path(model_dir), input_paths or {}
    paths = {}
    for key in keys or MODEL_REPOS:
        repo, skip = MODEL_REPOS[key]
        given = input_paths.get(key)
        if given and (Path(given) / "config.json").exists():
            paths[key] = Path(given)
            continue
        local = model_dir / repo.split("/")[-1]
        marker = local / ".download_complete"
        if not marker.exists():
            t0 = time.time()
            try:
                snapshot_download(repo_id=repo, local_dir=local, ignore_patterns=skip or None, token=token)
            except Exception as e:  # e.g. gated Llama without a token
                print(f"✗ {repo} could not be downloaded ({type(e).__name__}); skipped.")
                continue
            marker.touch()
            print(f"✓ {repo} downloaded ({(time.time() - t0) / 60:.1f} min)")
        paths[key] = local
    return paths


def load_reranker(path, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, **dtype_kwargs(device)).to(device).eval()
    return tok, model


def load_embedder(path, device):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, **dtype_kwargs(device)).to(device).eval()
    return tok, model


def rerank_scores(tok, model, queries, passages, device, batch_size=32, max_length=512, label=None):
    """Main-model score (0-1, sigmoid of the logit) for each (query, passage) pair."""
    import torch
    n = len(queries)
    scores = np.zeros(n, dtype=np.float32)
    order = np.argsort([len(q) + len(p) for q, p in zip(queries, passages)])[::-1]  # longest first
    progress = Progress(n, label) if label else None
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            enc = tok([queries[i] for i in idx], [passages[i] for i in idx], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(device)
            logits = model(**enc).logits.view(-1).float()
            scores[idx] = torch.sigmoid(logits).cpu().numpy()
            if progress:
                progress.update(start + len(idx))
    if progress:
        progress.finish()
    return scores


def embed_texts(tok, model, texts, device, batch_size=32, max_length=512, label=None):
    """bge-m3 dense vectors: the [CLS] token, normalised to length 1."""
    import torch
    import torch.nn.functional as F
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])[::-1]
    progress = Progress(len(texts), label) if label else None
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(device)
            cls = model(**enc).last_hidden_state[:, 0]
            vectors[idx] = F.normalize(cls.float(), dim=-1).cpu().numpy()
            if progress:
                progress.update(start + len(idx))
    if progress:
        progress.finish()
    return vectors
