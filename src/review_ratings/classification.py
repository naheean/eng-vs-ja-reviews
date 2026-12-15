"""Zero-shot sentiment classification: reranker vs Llama 3.2 vs Qwen2.5 (notebook Section 9)."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .config import SENT_NAMES
from .models import rerank_scores
from .utils import Progress, dtype_kwargs

# One sentence per class; the reranker picks the sentence that best matches the review.
LABEL_SETS = {
    "EN-1": ["This review is negative.", "This review is neutral.", "This review is positive."],
    "EN-2": ["The customer is unhappy with the product.", "The customer thinks the product is okay.",
             "The customer is happy with the product."],
    "EN-3": ["I hated this product.", "This product is okay.", "I loved this product."],
    "JA-1": ["このレビューは否定的です。", "このレビューは中立的です。", "このレビューは肯定的です。"],
}

LLM_SYSTEM = "You are a sentiment classifier for product reviews."
LLM_INSTRUCTION = ("Classify the sentiment of the following product review as negative, neutral, or positive. "
                   "The review may be written in English or Japanese.\n"
                   "Answer with exactly one word: negative, neutral, or positive.\n\nReview:\n{review}")


def scores(y_true, y_pred):
    """Accuracy, macro-F1 and the share of unanswered predictions (-1)."""
    y_pred = np.asarray(y_pred)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro-F1": f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2]),
            "unanswered (%)": 100 * (y_pred < 0).mean()}


def reranker_classify(tok, model, texts, sentences, device, batch_size=32, max_length=512, label=None):
    """Class = index of the label sentence with the highest reranker score."""
    queries = [s for _ in texts for s in sentences]
    passages = [t for t in texts for _ in sentences]
    s = rerank_scores(tok, model, queries, passages, device, batch_size, max_length, label)
    return s.reshape(-1, len(sentences)).argmax(axis=1)


def parse_label(answer):
    """First sentiment word found in an LLM answer -> 0/1/2, or -1 if none."""
    answer = answer.lower()
    found = {i: answer.find(name) for i, name in enumerate(SENT_NAMES) if name in answer}
    return min(found, key=found.get) if found else -1


def load_llm(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, low_cpu_mem_usage=True,
                                                 **dtype_kwargs(device)).to(device).eval()
    cfg = model.generation_config
    cfg.do_sample, cfg.temperature, cfg.top_p, cfg.top_k = False, None, None, None   # greedy decoding
    return tok, model


def llm_classify(tok, model, texts, device, batch_size=16, label="LLM"):
    """Zero-shot classification with a chat LLM; reviews are cut at 1,500 characters."""
    import torch
    prompts = [tok.apply_chat_template([{"role": "system", "content": LLM_SYSTEM},
                                        {"role": "user", "content": LLM_INSTRUCTION.format(review=t[:1500])}],
                                       tokenize=False, add_generation_prompt=True) for t in texts]
    preds = np.full(len(texts), -1)
    order = np.argsort([len(p) for p in prompts])[::-1]
    progress = Progress(len(texts), label)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(device)
            out = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
            answers = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            preds[idx] = [parse_label(a) for a in answers]
            progress.update(start + len(idx))
    progress.finish()
    return preds
