"""Flower client for RING.

Run through run_flower.py for simulation, or directly with Flower's client CLI
when deploying real clients.
"""
from __future__ import annotations

import copy
from typing import Dict, Optional

import flwr as fl
import torch

from opacus.grad_sample import GradSampleModule
from models.Update import LocalUpdateDP, LocalUpdateDPSerial
from .task import build_model, get_parameters, load_data, set_parameters, strip_prefix_dict


class RingClient(fl.client.NumPyClient):
    def __init__(self, cid: str, args, dataset_train, dict_users):
        self.cid = int(cid)
        self.args = args
        self.dataset_train = dataset_train
        self.dict_users = dict_users
        self.is_attacker = bool(args.attack and self.cid < args.num_attacker)
        updater_cls = LocalUpdateDPSerial if args.serial else LocalUpdateDP
        self.local = updater_cls(
            args,
            dataset=dataset_train,
            idxs=dict_users[self.cid],
            attack=self.is_attacker,
            attacker=self.is_attacker,
        )
        self.model = build_model(args)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        round_num = int(config.get("server_round", 0))
        set_parameters(self.model, parameters)
        local_model = copy.deepcopy(self.model)
        if self.args.dp_mechanism != "no_dp":
            local_model = GradSampleModule(local_model)
        weights, loss, lr = self.local.train(local_model)
        weights = strip_prefix_dict(weights)
        self.model.load_state_dict(weights, strict=True)
        for param in local_model.parameters():
            if hasattr(param, "grad_sample"):
                del param.grad_sample
        metrics = {
            "loss": float(loss),
            "lr": float(lr),
            "cid": self.cid,
            "is_attacker": int(self.is_attacker),
            "server_round": round_num,
        }
        return get_parameters(self.model), len(self.local.idxs), metrics

    def evaluate(self, parameters, config):
        # Server-side evaluation is used for this project because the original
        # metrics depend on shared test/backdoor datasets and defense state.
        set_parameters(self.model, parameters)
        return 0.0, len(self.local.idxs), {}


def client_fn(cid: str, args=None, dataset_train=None, dict_users=None):
    if args is None or dataset_train is None or dict_users is None:
        raise RuntimeError("Use make_client_fn(args) for simulation runs")
    return RingClient(cid, args, dataset_train, dict_users).to_client()


def make_client_fn(args):
    dataset_train, _, dict_users, _ = load_data(args)

    def _client_fn(cid: str):
        return RingClient(cid, args, dataset_train, dict_users).to_client()

    return _client_fn
