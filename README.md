# Federated fraud detection: five banks, one model, no shared data

Banks see different slices of fraud, but they can't pool customer transactions. This project simulates five banks that train one fraud model together with **federated learning**. Each bank trains on its own data, and only model updates leave the bank. It then asks three questions:

1. Does a bank do better inside the federation than on its own?
2. How close does federated training get to the (not allowed) option of pooling all the data?
3. What does adding **differential privacy** to the updates cost in accuracy?

Built with [Flower](https://flower.ai) and PyTorch, on the public [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle (284,807 card transactions, 492 frauds, 0.17%).

## Results

All numbers are on the same held-out test set (20% of the data, stratified), averaged over 3 seeds. Accuracy is useless here (predicting "never fraud" scores 99.8%), so the metrics are **F1** and **PR-AUC**.

![Methods compared](results/plots/methods.png)

| Setup | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| Each bank alone (average of 5) | 0.76 ± 0.01 | 0.79 | 0.76 | 0.77 ± 0.04 |
| **FedAvg** | **0.83 ± 0.03** | 0.85 | 0.81 | 0.81 ± 0.04 |
| **FedProx** (mu 0.01) | **0.83 ± 0.03** | 0.82 | 0.84 | 0.81 ± 0.06 |
| Pooled data (upper bound, not allowed) | 0.82 ± 0.01 | 0.81 | 0.84 | 0.85 ± 0.03 |

- **Federated beats going alone.** The shared model averages F1 0.83 against 0.76 for a bank on its own.
- **Federated reaches the pooled-data F1** (0.83 vs 0.82) without moving a single transaction. Pooling still ranks fraud better overall (PR-AUC 0.85 vs 0.81).
- **FedProx and FedAvg tie on this split.** FedProx is built for very different clients, but with one shared feature space and 1 local epoch per round, plain FedAvg already copes.

### Who gains the most

The banks are deliberately uneven: Bank A is the biggest but sees almost no fraud, and Bank E is small but fraud-heavy.

![Per-bank gains](results/plots/per_bank.png)

Bank A, with only 16 training frauds, gets the biggest lift: F1 0.66 alone vs 0.83 in the federation. That's the business case: the bank with the least fraud history learns the patterns other banks have already seen.

### The price of privacy

Model updates can still leak information, so the server can clip each bank's update and add Gaussian noise (Flower's `DifferentialPrivacyServerSideFixedClipping`, clipping norm 1.0).

![Privacy trade-off](results/plots/privacy_tradeoff.png)

| Noise multiplier | 0 (none) | 0.1 | 0.3 | 0.5 | 1.0 |
|---|---|---|---|---|---|
| F1 | 0.83 | 0.82 | 0.81 | 0.65 ± 0.27 | 0.46 ± 0.29 |

Light noise is almost free. From 0.5 upwards, training becomes unstable and some seeds collapse. With only 5 banks, each bank's update carries a lot of weight, so strong formal privacy would need many more participants. I report noise levels and did not compute a formal privacy budget (epsilon). With 5 clients and 20 rounds it would be weak, so treat this as a picture of the accuracy cost, not a privacy guarantee.

## How it works

```
             ┌────────── server (Flower ServerApp) ──────────┐
             │  FedAvg / FedProx  (+ optional DP clipping)   │
             └──────▲──────────────────────────────┬─────────┘
          weights   │                              │  global model
   ┌────────┬───────┴─┬─────────┬─────────┐        ▼
 Bank A   Bank B    Bank C    Bank D    Bank E   (Flower ClientApps)
 local    local     local     local     local    each trains 1 epoch per round
 data     data      data      data      data     on data that never leaves it
```

- **Data split** (`fedfraud/data.py`): 80% of the data goes to the banks, with fixed shares of legitimate rows (35/25/18/13/9%) and of frauds (5/10/20/25/40%). That gives fraud rates from 0.02% to 0.76%. Each bank keeps 15% of its share for validation.
- **Features:** the 28 anonymised PCA features, log amount and time of day, all with fixed transforms, so no bank needs another bank's statistics.
- **Model** (`fedfraud/model.py`): a small MLP (31 → 64 → 32 → 1) with a weighted loss for the rare fraud class. Every setup gets the same model and the same 20 passes over the data (20 epochs, or 20 rounds × 1 local epoch).
- **Choosing the alert threshold without sharing data:** each bank reports only how many true positives, false positives and false negatives it would get at 99 candidate thresholds on its validation set. The server sums the counts and picks the threshold with the best F1. A test checks that summed counts equal pooled counts.
- **Training** (`fedfraud/federated.py`): Flower's simulation engine runs the five banks as `ClientApp`s. FedProx adds the proximal term to each bank's local loss.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) on Kaggle, published by the Machine Learning Group at ULB (Université Libre de Bruxelles). It holds two days of European card transactions from September 2013. Features V1 to V28 are anonymised PCA components, plus `Time`, `Amount` and the `Class` label (1 = fraud). It's released under the Open Database License (DbCL v1.0). The CSV is not stored in this repo.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is enough
pip install -r requirements.txt
python scripts/download_data.py        # about 100 MB, checks row and fraud counts
                                       # (or download creditcard.csv from Kaggle into data/)
python scripts/run_experiments.py      # about 10 minutes on 4 CPU cores, writes results/
python scripts/make_plots.py
python -m pytest -q                    # unit tests plus a 5-round Flower simulation
```

Result tables: `results/summary.csv` (mean and std), `results/runs.csv` (every run), `results/local_per_bank.csv` and `results/banks.csv` (bank sizes and fraud counts).

## Limitations

- It's a simulation on one machine. Real deployments add networking, secure aggregation and dropout handling.
- All banks share one feature space (horizontal federated learning), and the dataset's features are already anonymised PCA components.
- The shared test set is only used to score the experiments. In a real consortium, each bank would evaluate on its own data.
- Hyperparameters (learning rate, FedProx mu, clipping norm) were set once and not tuned per method.

## Background

This is a personal rebuild of an idea from my research work on privacy-preserving fraud detection, written from scratch on public data.
