"""Custom Flower strategy that reuses the original RING aggregation/defense code."""
from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import torch
from flwr.common import FitRes, Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy

from models.DeepS import DeepSight
from models.Fed import FedWeightAvg, FedWeightAvg_noise, FedWeightAvg_random
from models.FLShield import FLShield
from models.Flame import flame
from models.Freqfed import FreqFed
from models.Krum import multi_krum
from models.Measa import Mesas
from .task import (
    build_model,
    evaluate_model,
    get_model_keys,
    get_parameters,
    get_update,
    parameters_to_state_dict,
    set_parameters,
    state_dict_to_parameters,
)


class RingStrategy(fl.server.strategy.FedAvg):
    def __init__(self, args, dataset_train, dataset_test, extras=None, **kwargs):
        self.args = args
        self.dataset_train = dataset_train
        self.dataset_test = dataset_test
        self.extras = extras or {}
        self.global_model = build_model(args)
        self.first_call = True
        self.per_run = getattr(args, "round_indicator", 0)
        fraction_fit = kwargs.pop("fraction_fit", args.frac)
        min_fit_clients = kwargs.pop("min_fit_clients", max(1, int(args.frac * args.num_users)))
        min_available_clients = kwargs.pop("min_available_clients", args.num_users)
        super().__init__(
            fraction_fit=fraction_fit,
            min_fit_clients=min_fit_clients,
            min_available_clients=min_available_clients,
            initial_parameters=ndarrays_to_parameters(get_parameters(self.global_model)),
            evaluate_fn=self.evaluate_global,
            on_fit_config_fn=lambda rnd: {"server_round": rnd},
            **kwargs,
        )

    def configure_fit(self, server_round, parameters, client_manager):
        # Let Flower sample clients, but make the round number available to each client.
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures):
        if failures:
            print(f"Round {server_round}: {len(failures)} client failures")
        if not results:
            return None, {}

        global_params = parameters_to_ndarrays(self.current_parameters)
        global_state = parameters_to_state_dict(self.global_model, global_params)
        self.global_model.load_state_dict(global_state, strict=True)

        local_states = []
        updates = []
        lengths = []
        users = []
        losses = []
        for _, fit_res in results:
            arrays = parameters_to_ndarrays(fit_res.parameters)
            state = parameters_to_state_dict(self.global_model, arrays)
            local_states.append(state)
            updates.append(get_update(state, global_state))
            lengths.append(int(fit_res.num_examples))
            users.append(int(fit_res.metrics.get("cid", len(users))))
            if "loss" in fit_res.metrics:
                losses.append(float(fit_res.metrics["loss"]))

        if not getattr(self.args, "re_weight", False):
            weight_lengths = [1 for _ in lengths]
        else:
            weight_lengths = lengths

        defense = (self.args.defense or "").lower()
        if defense == "deepsight":
            new_state = DeepSight(
                global_model=copy.deepcopy(self.global_model), user_list=users, args=self.args,
                w_list=local_states, w_update=updates, per_run=self.per_run,
                first_call=self.first_call, w_length=weight_lengths, debug=True,
            )
        elif defense == "krum":
            new_state = multi_krum(
                gradients=updates, n_attackers=self.args.num_attacker, args=self.args,
                per_run=self.per_run, first_call=self.first_call, w_length=weight_lengths,
                global_model=copy.deepcopy(self.global_model), multi_k=True, debug=True,
            )
        elif defense == "flame":
            new_state = flame(
                local_model=local_states, update_params=updates, global_model=copy.deepcopy(self.global_model),
                args=self.args, per_run=self.per_run, first_call=self.first_call,
                w_length=weight_lengths, debug=True,
            )
        elif defense == "flshield":
            new_state = FLShield(
                w_list=local_states, global_model=copy.deepcopy(self.global_model), dataset_test=self.dataset_test,
                args=self.args, w_updates=updates, per_run=self.per_run,
                first_call=self.first_call, w_length=weight_lengths, debug=True,
            )
        elif defense == "freqfed":
            new_state = FreqFed(
                w_updates=local_states, global_model=copy.deepcopy(self.global_model),
                num_clients=len(results), args=self.args, per_run=self.per_run,
                first_call=self.first_call, w_length=weight_lengths, debug=True,
            )
        elif defense == "mesas":
            new_state = Mesas(
                params=local_states, global_model=copy.deepcopy(self.global_model), args=self.args,
                per_run=self.per_run, first_call=self.first_call, w_length=weight_lengths, debug=True,
            )
        else:
            if self.args.central_noise == 0:
                if self.args.random_drop != 0:
                    new_state = FedWeightAvg_random(updates, global_state, weight_lengths, self.args.random_drop)
                else:
                    new_state = FedWeightAvg(updates, global_state, weight_lengths)
            else:
                new_state = FedWeightAvg_noise(updates, global_state, weight_lengths, self.args.central_noise)

        self.global_model.load_state_dict(new_state, strict=True)
        self.current_parameters = ndarrays_to_parameters(state_dict_to_parameters(new_state))
        self.first_call = False
        metrics = {
            "client_loss": float(np.mean(losses)) if losses else 0.0,
            "num_clients": len(results),
            "num_attackers_sampled": sum(int(r.metrics.get("is_attacker", 0)) for _, r in results),
        }
        return self.current_parameters, metrics

    def initialize_parameters(self, client_manager):
        params = super().initialize_parameters(client_manager)
        self.current_parameters = params
        return params

    def evaluate_global(self, server_round, parameters, config):
        set_parameters(self.global_model, parameters)
        loss, metrics = evaluate_model(self.global_model, self.dataset_train, self.dataset_test, self.args, self.extras)
        print(f"Round {server_round}: loss={loss}, metrics={metrics}")
        return loss, metrics
