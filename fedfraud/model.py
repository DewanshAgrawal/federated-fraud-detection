"""The shared model, local training (with an optional FedProx term) and fraud metrics."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch import nn

N_FEATURES = 31
THRESHOLDS = np.linspace(0.01, 0.99, 99)
POS_WEIGHT = 10.0  # mild up-weighting of fraud; the same for every method


class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEATURES, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def get_weights(model):
    return [p.detach().cpu().numpy().copy() for p in model.state_dict().values()]


def set_weights(model, weights):
    model.load_state_dict({k: torch.tensor(w) for k, w in zip(model.state_dict().keys(), weights)})


def train(model, x, y, epochs=1, lr=1e-3, batch_size=512, proximal_mu=0.0, seed=0):
    """Plain local training. With proximal_mu > 0 it adds FedProx's pull towards the global weights."""
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    global_params = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT))
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(xt), generator=g).split(batch_size):
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            if proximal_mu > 0:
                loss = loss + proximal_mu / 2 * sum(((p - gp) ** 2).sum() for p, gp in zip(model.parameters(), global_params))
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(x))).numpy()


def threshold_counts(y, p):
    """True positives, false positives and false negatives at each threshold.
    A bank can share these counts without sharing a single transaction."""
    pred = p[None, :] >= THRESHOLDS[:, None]
    pos = y[None, :] == 1
    return np.stack([(pred & pos).sum(1), (pred & ~pos).sum(1), (~pred & pos).sum(1)], axis=1)


def best_threshold(counts):
    tp, fp, fn = counts[:, 0], counts[:, 1], counts[:, 2]
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return float(THRESHOLDS[int(np.argmax(f1))])


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, p),
        "threshold": threshold,
    }
