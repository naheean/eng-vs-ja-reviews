"""Default settings, identical to the Settings cell (Section 1.3) of the notebook."""
from dataclasses import dataclass, field

LANGS = ["en", "ja"]
LANG_NAMES = {"en": "English", "ja": "Japanese"}
SPLITS = ["train", "validation", "test"]
SENT_NAMES = ["negative", "neutral", "positive"]

DATASET_REPO = "mteb/amazon_reviews_multi"

# key: (Hugging Face repo, files to skip when downloading)
MODEL_REPOS = {
    "reranker": ("BAAI/bge-reranker-v2-m3", ["*.onnx", "onnx/*"]),
    "embedder": ("BAAI/bge-m3", ["*.onnx", "onnx/*", "colbert_linear.pt", "sparse_linear.pt", "imgs/*"]),
    "translator": ("Helsinki-NLP/opus-mt-ja-en", ["*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*", "rust_model*"]),
    "llama": ("meta-llama/Llama-3.2-3B-Instruct", ["original/*"]),
    "qwen": ("Qwen/Qwen2.5-3B-Instruct", []),
}

MODEL_NAMES = {
    "reranker_zeroshot": "bge-reranker-v2-m3 (zero-shot)",
    "reranker_finetuned": "bge-reranker-v2-m3 (fine-tuned)",
    "llama": "Llama-3.2-3B-Instruct",
    "qwen": "Qwen2.5-3B-Instruct",
}


@dataclass
class Settings:
    # Data
    n_ja_reviews: int = 5000
    en_pool_split: str = "test"
    en_pool_size: int = 5000
    random_seed: int = 42

    # Matching (main model)
    top_k_candidates: int = 10
    sim_threshold: float = 0.70
    max_length: int = 512

    # Model comparison
    n_eval_per_lang: int = 1000
    n_prompt_selection: int = 500

    # Fine-tuning
    ft_train_lang: str = "en"          # "en", "ja" or "both"
    ft_n_train: int = 10000
    ft_epochs: int = 1
    ft_learning_rate: float = 2e-5
    ft_batch_size: int = 16
    ft_max_length: int = 256

    # Runtime
    batch_size: int = 32
    alpha: float = 0.05
    robustness_thresholds: list = field(default_factory=lambda: [0.5, 0.6, 0.7, 0.8, 0.9])
