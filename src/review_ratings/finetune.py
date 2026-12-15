"""Fine-tuning the reranker for sentiment as a pair task (notebook Section 10).

Each review becomes three (label sentence, review) pairs; the correct sentence has target 1, the
other two target 0. Training uses BCE loss, AdamW, linear warm-up/decay, fp16 and gradient checkpointing.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .data import stars_to_sentiment
from .utils import Progress, free_gpu_memory


def build_training_pairs(texts, stars, label_sentences):
    """Return (sentences, reviews, targets) with three pairs per review."""
    sent = stars_to_sentiment(stars)
    k = len(label_sentences)
    pair_q = [label_sentences[j] for _ in range(len(sent)) for j in range(k)]
    pair_p = [t for t in texts for _ in range(k)]
    pair_y = np.array([1.0 if j == s else 0.0 for s in sent for j in range(k)], dtype=np.float32)
    return pair_q, pair_p, pair_y


def finetune_reranker(base_path, out_dir, pair_q, pair_p, pair_y, device,
                      epochs=1, lr=2e-5, batch_size=16, max_length=256, seed=42):
    """Train, save the model to `out_dir` and return the per-step loss history."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(base_path, local_files_only=True).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    use_amp = device == "cuda"
    steps_per_epoch = math.ceil(len(pair_y) / batch_size)
    total_steps = steps_per_epoch * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    history, step_no = [], 0

    for epoch in range(epochs):
        order = rng.permutation(len(pair_y))
        progress = Progress(steps_per_epoch, f"Fine-tuning epoch {epoch + 1}/{epochs} (steps)")
        for s in range(steps_per_epoch):
            idx = order[s * batch_size:(s + 1) * batch_size]
            enc = tok([pair_q[i] for i in idx], [pair_p[i] for i in idx], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(device)
            target = torch.tensor(pair_y[idx], device=device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits.view(-1)
            loss = loss_fn(logits.float(), target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step_no += 1
            history.append({"step": step_no, "epoch": epoch + 1, "loss": loss.item()})
            progress.update(s + 1)
        progress.finish()

    model.eval()
    if device == "cuda":
        model.half()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    hist = pd.DataFrame(history)
    hist.to_csv(out_dir / "training_history.csv", index=False)
    del model
    free_gpu_memory()
    return hist
