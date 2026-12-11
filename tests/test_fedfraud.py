import os

import numpy as np
import pandas as pd
import pytest

from fedfraud import data, model

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")


def fake_frame(n=20_000, frauds=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = rng.uniform(0, 172_800, n)
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = 0
    df.loc[rng.choice(n, frauds, replace=False), "Class"] = 1
    df.loc[df.Class == 1, "V14"] -= 6  # make fraud learnable
    return df


def test_features_shape_and_no_nans():
    x, y = data.features(fake_frame())
    assert x.shape == (20_000, model.N_FEATURES) and not np.isnan(x).any()
    assert y.sum() == 200


def test_partition_is_complete_disjoint_and_non_iid():
    y = fake_frame()["Class"].to_numpy()
    parts = data.partition(y, seed=0)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(y) == len(np.unique(allidx))
    rates = [y[p].mean() for p in parts]
    assert rates == sorted(rates) and rates[-1] > 5 * rates[0]  # banks really differ


def test_threshold_from_counts_matches_pooled():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.05).astype(float)
    p = np.clip(y * 0.6 + rng.random(5000) * 0.5, 0, 1)
    split = [slice(0, 2000), slice(2000, 5000)]
    summed = sum(model.threshold_counts(y[s], p[s]) for s in split)
    assert np.array_equal(summed, model.threshold_counts(y, p))
    assert model.metrics(y, p, model.best_threshold(summed))["f1"] > 0.5


def test_local_training_learns():
    x, y = data.features(fake_frame())
    m = model.train(model.FraudNet(), x, y, epochs=3)
    assert model.metrics(y, model.predict(m, x), 0.5)["pr_auc"] > 0.5


@pytest.mark.slow
def test_federated_round_trip(tmp_path):
    from fedfraud.federated import run
    x, y = data.features(fake_frame())
    data.save_banks(data.bank_splits(x, y, seed=0), tmp_path)
    w = run(tmp_path, "fedprox", rounds=5, seed=0)
    m = model.FraudNet()
    model.set_weights(m, w)
    # Fraud is 1% of rows, so a random model scores about 0.01 PR-AUC.
    assert model.metrics(y, model.predict(m, x), 0.5)["pr_auc"] > 0.05
