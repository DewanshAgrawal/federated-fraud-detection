"""Draw the README charts from the result tables in results/."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PLOTS = RES / "plots"
GREY, BLUE, ORANGE = "#9aa0a6", "#2f6fbe", "#e07b39"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def methods_chart(runs):
    order = ["local (bank average)", "fedavg", "fedprox", "central (pooled)"]
    labels = ["Each bank\nalone", "FedAvg", "FedProx", "Pooled data\n(not allowed)"]
    g = runs[runs.method.isin(order)].groupby("method")
    mean, std = g[["f1", "pr_auc"]].mean().loc[order], g[["f1", "pr_auc"]].std().loc[order]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = range(len(order))
    ax.bar([i - 0.2 for i in xs], mean.f1, 0.4, yerr=std.f1, color=BLUE, label="F1", capsize=3)
    ax.bar([i + 0.2 for i in xs], mean.pr_auc, 0.4, yerr=std.pr_auc, color=ORANGE, label="PR-AUC", capsize=3)
    for i in range(len(order)):
        ax.text(i - 0.2, mean.f1.iloc[i] + std.f1.iloc[i] + 0.02, f"{mean.f1.iloc[i]:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, mean.pr_auc.iloc[i] + std.pr_auc.iloc[i] + 0.02, f"{mean.pr_auc.iloc[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(list(xs), labels)
    ax.set_ylim(0, 1.1)
    ax.set_title("Fraud detection on the held-out test set (mean of 3 seeds)", pad=24)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "methods.png", dpi=160)


def banks_chart(per_bank, runs, banks):
    alone = per_bank.groupby("bank")["f1"].mean()
    fed = runs[runs.method == "fedprox"]["f1"].mean()
    info = banks.groupby("bank")[["train_frauds", "fraud_rate_pct"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = range(len(alone))
    ax.bar(xs, alone.values, 0.55, color=GREY, label="Trained alone")
    ax.axhline(fed, color=BLUE, lw=2, label=f"Federated model (FedProx), F1 {fed:.2f}")
    ax.set_xticks(list(xs), [f"{b}\n{int(info.loc[b, 'train_frauds'])} frauds\n{info.loc[b, 'fraud_rate_pct']:.2f}% rate" for b in alone.index])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 on the shared test set")
    ax.set_title("What each bank gains by joining the federation", pad=24)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "per_bank.png", dpi=160)


def dp_chart(runs):
    base = runs[runs.method == "fedavg"]["f1"]
    dp = runs[runs.method == "fedavg + DP"].groupby("noise_multiplier")["f1"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [0.0] + list(dp.index)
    ys = [base.mean()] + list(dp["mean"])
    es = [base.std()] + list(dp["std"])
    ax.errorbar(xs, ys, yerr=es, color=BLUE, marker="o", capsize=3)
    for x_, y_ in zip(xs, ys):
        ax.text(x_, y_ + 0.04, f"{y_:.2f}", ha="center", fontsize=9)
    ax.set_xlabel("Noise multiplier (0 = no differential privacy)")
    ax.set_ylabel("F1 on the test set")
    ax.set_ylim(0, 1)
    ax.set_title("Privacy costs accuracy: FedAvg with DP noise on the bank updates")
    fig.tight_layout()
    fig.savefig(PLOTS / "privacy_tradeoff.png", dpi=160)


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RES / "runs.csv")
    methods_chart(runs)
    banks_chart(pd.read_csv(RES / "local_per_bank.csv"), runs, pd.read_csv(RES / "banks.csv"))
    dp_chart(runs)
    print("charts written to", PLOTS)
