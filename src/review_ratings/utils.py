"""Progress printing, caching and GPU helpers (notebook Section 1.5)."""
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd


class Progress:
    """Prints one short line every 10% instead of a progress bar."""

    def __init__(self, total, label):
        self.total, self.label = max(int(total), 1), label
        self.next_pct, self.start = 10, time.time()
        print(f"{label}: started ({self.total:,} items)")

    def update(self, done):
        pct = 100 * done / self.total
        if pct >= self.next_pct:
            mins = (time.time() - self.start) / 60
            print(f"   {int(pct // 10) * 10:3d}%  {min(done, self.total):,}/{self.total:,}  ({mins:.1f} min)")
            self.next_pct = int(pct // 10) * 10 + 10

    def finish(self):
        print(f"{self.label}: done in {(time.time() - self.start) / 60:.1f} min")


def cached_npy(path, compute_fn, reuse=True):
    """Load a saved .npy result if it exists, otherwise compute and save it."""
    path = Path(path)
    if reuse and path.exists():
        return np.load(path)
    arr = compute_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def cached_csv(path, compute_fn, reuse=True):
    """Load a saved CSV result if it exists, otherwise compute and save it."""
    path = Path(path)
    if reuse and path.exists():
        return pd.read_csv(path, encoding="utf-8-sig")
    df = compute_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def dtype_kwargs(device):
    """`dtype=` for Transformers >= 4.56, `torch_dtype=` for older versions."""
    import torch
    import transformers
    from packaging import version
    dtype = torch.float16 if device == "cuda" else torch.float32
    arg = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"
    return {arg: dtype}


def free_gpu_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
