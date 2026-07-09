#!/usr/bin/env python
"""Run the RING project through the Flower simulator.

Example:
  python run_flower.py --dataset mnist --iid qty --epochs 5 --num_users 20 --frac 0.2 --gpu -1 --dp_mechanism no_dp
"""
from __future__ import annotations

import random

import flwr as fl
import numpy as np
import torch

from utils.options import args_parser
from flower_ring.client_app import make_client_fn
from flower_ring.strategy import RingStrategy
from flower_ring.task import configure_device, load_data


def main():
    args = args_parser()
    configure_device(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    dataset_train, dataset_test, dict_users, extras = load_data(args)
    client_fn = make_client_fn(args)
    strategy = RingStrategy(args, dataset_train, dataset_test, extras=extras)

    # Flower simulation runs all clients in one process/machine but through the
    # Flower client/server APIs. For true multi-process deployment, reuse
    # flower_ring.client_app.RingClient and flower_ring.strategy.RingStrategy.
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.num_users,
        config=fl.server.ServerConfig(num_rounds=args.epochs),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0 if args.gpu == -1 else 1},
    )


if __name__ == "__main__":
    main()
