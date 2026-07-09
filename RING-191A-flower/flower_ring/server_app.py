"""Flower server helpers for RING."""
from __future__ import annotations

import flwr as fl

from .strategy import RingStrategy
from .task import build_model, get_parameters, load_data


def make_strategy(args):
    dataset_train, dataset_test, _, extras = load_data(args)
    return RingStrategy(args, dataset_train, dataset_test, extras=extras)


def server_fn(context=None, args=None):
    if args is None:
        raise RuntimeError("Pass parsed args when creating the server app")
    strategy = make_strategy(args)
    return fl.server.ServerAppComponents(strategy=strategy)
