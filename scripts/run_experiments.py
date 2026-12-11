"""Run every experiment and write the result tables to results/.

Methods: each bank alone, all data pooled (upper bound), FedAvg, FedProx, and FedAvg with
differential privacy at several noise levels. Every method uses the same model, the same
number of passes over the data and the same held-out test set, over 3 seeds.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
os.environ.setdefault("RAY_DEDUP_LOGS", "1")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from fedfraud import data, model
from fedfraud.federated import run as run_federated

ROOT = Path(__file__).resolve().parent.parent


def fit(x, y, epochs, seed):
    torch.manual_seed(seed)
    return model.train(model.FraudNet(), x, y, epochs=epochs, seed=seed)


def score(m, banks, x_test, y_test, method, seed, **extra):
    """Pick the threshold from the banks' validation counts, then score on the test set."""
    counts = sum(model.threshold_counts(b["y_val"], model.predict(m, b["x_val"])) for b in banks)
    row = {"method": method, "seed": seed, **extra}
    row.update(model.metrics(y_test, model.predict(m, x_test), model.best_threshold(counts)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "creditcard.csv"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 0.3, 0.5, 1.0])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    x, y = data.load(args.csv)
    rows, per_bank, banks_info = [], [], []
    jobs = [(s, j) for s in args.seeds for j in ["local", "central", "fedavg", "fedprox"] + [f"dp:{n}" for n in args.noise]]
    bar = tqdm(jobs, desc="experiments")
    cache = {}
    for seed, job in bar:
        bar.set_postfix(seed=seed, job=job)
        if seed not in cache:
            x_tr, x_te, y_tr, y_te = data.split_test(x, y, seed)
            banks = data.bank_splits(x_tr, y_tr, seed)
            folder = out / "_partitions" / f"seed{seed}"
            data.save_banks(banks, folder)
            cache = {seed: (banks, x_te, y_te, folder)}
            for i, b in enumerate(banks):
                banks_info.append({"seed": seed, "bank": data.BANKS[i], "train_rows": len(b["y_train"]),
                                   "train_frauds": int(b["y_train"].sum()), "fraud_rate_pct": 100 * b["y_train"].mean()})
        banks, x_te, y_te, folder = cache[seed]

        if job == "local":
            bank_rows = []
            for i, b in enumerate(banks):
                m = fit(b["x_train"], b["y_train"], args.rounds, seed)
                r = score(m, [b], x_te, y_te, "local", seed, bank=data.BANKS[i])
                per_bank.append(r)
                bank_rows.append(r)
            avg = {k: np.mean([r[k] for r in bank_rows]) for k in ["f1", "precision", "recall", "pr_auc"]}
            rows.append({"method": "local (bank average)", "seed": seed, **avg})
        elif job == "central":
            xa = np.concatenate([b["x_train"] for b in banks])
            ya = np.concatenate([b["y_train"] for b in banks])
            rows.append(score(fit(xa, ya, args.rounds, seed), banks, x_te, y_te, "central (pooled)", seed))
        else:
            if job.startswith("dp:"):
                noise = float(job[3:])
                w = run_federated(folder, "fedavg", rounds=args.rounds, noise_multiplier=noise, clipping_norm=args.clip, seed=seed)
                name, extra = "fedavg + DP", {"noise_multiplier": noise}
            else:
                w = run_federated(folder, job, rounds=args.rounds, seed=seed)
                name, extra = job, {}
            m = model.FraudNet()
            model.set_weights(m, w)
            rows.append(score(m, banks, x_te, y_te, name, seed, **extra))
        pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)

    pd.DataFrame(per_bank).to_csv(out / "local_per_bank.csv", index=False)
    pd.DataFrame(banks_info).to_csv(out / "banks.csv", index=False)
    runs = pd.DataFrame(rows)
    runs["noise_multiplier"] = runs.get("noise_multiplier", np.nan)
    summary = (runs.fillna({"noise_multiplier": 0})
               .groupby(["method", "noise_multiplier"], sort=False)[["f1", "precision", "recall", "pr_auc"]]
               .agg(["mean", "std"]).round(3))
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
