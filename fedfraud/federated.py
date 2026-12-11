"""Flower apps: each bank is a ClientApp, the consortium server runs FedAvg, FedProx or DP-FedAvg."""
import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import DifferentialPrivacyServerSideFixedClipping, FedAvg, FedProx
from flwr.simulation import run_simulation

from .data import load_bank
from .model import FraudNet, train

client_app = ClientApp()


@client_app.train()
def bank_train(msg: Message, context: Context) -> Message:
    cfg = msg.content["config"]
    torch.set_num_threads(1)
    bank = load_bank(cfg["data-dir"], int(context.node_config["partition-id"]))
    model = FraudNet()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    train(model, bank["x_train"], bank["y_train"], epochs=int(cfg["local-epochs"]), lr=float(cfg["lr"]),
          proximal_mu=float(cfg["proximal-mu"]), seed=int(cfg["seed"]) * 1000 + int(cfg["server-round"]))
    content = RecordDict({"arrays": ArrayRecord(model.state_dict()),
                          "metrics": MetricRecord({"num-examples": len(bank["y_train"])})})
    return Message(content=content, reply_to=msg)


def run(data_dir, method="fedavg", rounds=20, local_epochs=1, lr=1e-3, proximal_mu=0.01,
        noise_multiplier=0.0, clipping_norm=1.0, n_banks=5, seed=0):
    """Run one federated training in simulation and return the final global weights as numpy arrays."""
    out = {}
    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        torch.manual_seed(seed)
        common = dict(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=n_banks, min_available_nodes=n_banks)
        strategy = FedProx(proximal_mu=proximal_mu, **common) if method == "fedprox" else FedAvg(**common)
        if noise_multiplier > 0:
            strategy = DifferentialPrivacyServerSideFixedClipping(strategy, noise_multiplier, clipping_norm, n_banks)
        cfg = ConfigRecord({"data-dir": str(data_dir), "local-epochs": local_epochs, "lr": lr, "seed": seed,
                            "proximal-mu": proximal_mu if method == "fedprox" else 0.0})
        result = strategy.start(grid=grid, initial_arrays=ArrayRecord(FraudNet().state_dict()),
                                num_rounds=rounds, train_config=cfg)
        out["weights"] = [v.numpy() for v in result.arrays.to_torch_state_dict().values()]

    np.random.seed(seed)
    run_simulation(server_app=server_app, client_app=client_app, num_supernodes=n_banks,
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}})
    return out["weights"]
