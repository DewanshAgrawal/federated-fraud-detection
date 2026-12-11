"""Load the credit-card fraud data, build features and split it across simulated banks."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Five banks of very different size and fraud exposure (the hard, non-IID case).
BANKS = ["Bank A", "Bank B", "Bank C", "Bank D", "Bank E"]
SIZE_SHARE = np.array([0.35, 0.25, 0.18, 0.13, 0.09])   # share of all legitimate transactions
FRAUD_SHARE = np.array([0.05, 0.10, 0.20, 0.25, 0.40])  # share of all fraud cases


def features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fixed transforms only, so no bank needs another bank's statistics."""
    v = df[[f"V{i}" for i in range(1, 29)]].to_numpy(np.float32)
    amount = np.log1p(df["Amount"].to_numpy(np.float32))[:, None] / 5.0
    hour = (df["Time"].to_numpy(np.float32) % 86400) / 86400 * 2 * np.pi
    x = np.hstack([v, amount, np.sin(hour)[:, None], np.cos(hour)[:, None]]).astype(np.float32)
    return x, df["Class"].to_numpy(np.float32)


def load(csv: str | Path) -> tuple[np.ndarray, np.ndarray]:
    return features(pd.read_csv(csv))


def split_test(x, y, seed: int, test_size: float = 0.2):
    """Hold out a stratified test set that stands in for new traffic across all banks."""
    return train_test_split(x, y, test_size=test_size, stratify=y, random_state=seed)


def partition(y: np.ndarray, seed: int, size_share=SIZE_SHARE, fraud_share=FRAUD_SHARE) -> list[np.ndarray]:
    """Give each bank its share of legitimate and fraud rows. Returns row indices per bank."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in size_share]
    for label, share in ((0, size_share), (1, fraud_share)):
        idx = rng.permutation(np.flatnonzero(y == label))
        cuts = (np.cumsum(share)[:-1] * len(idx)).astype(int)
        for bank, chunk in enumerate(np.split(idx, cuts)):
            parts[bank].append(chunk)
    return [rng.permutation(np.concatenate(p)) for p in parts]


def bank_splits(x, y, seed: int, val_size: float = 0.15):
    """Each bank keeps 15% of its own data for validation (threshold choice)."""
    out = []
    for idx in partition(y, seed):
        xb, yb = x[idx], y[idx]
        xtr, xva, ytr, yva = train_test_split(xb, yb, test_size=val_size, stratify=yb, random_state=seed)
        out.append({"x_train": xtr, "y_train": ytr, "x_val": xva, "y_val": yva})
    return out


def save_banks(banks, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(banks):
        np.savez_compressed(folder / f"bank{i}.npz", **b)


def load_bank(folder: str | Path, i: int) -> dict:
    with np.load(Path(folder) / f"bank{i}.npz") as f:
        return {k: f[k] for k in f.files}
