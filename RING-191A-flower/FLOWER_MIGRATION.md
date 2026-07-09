# Flower migration for RING

This repository now includes a Flower-based orchestration layer alongside the original `BD_Attack_Collusion.py` runner.

## Added files

- `run_flower.py` - Flower simulation entry point.
- `flower_ring/task.py` - dataset loading, model construction, parameter conversion, and server-side evaluation.
- `flower_ring/client_app.py` - Flower client implementation that wraps the existing `LocalUpdateDP` / `LocalUpdateDPSerial` training classes.
- `flower_ring/strategy.py` - Flower strategy that reuses the original aggregation and defense implementations.
- `flower_ring/server_app.py` - helper for creating a Flower server strategy.
- `requirements-flower.txt` - extra runtime dependencies for Flower simulation.

## Run a smoke test

```bash
pip install -r requirements-flower.txt
python run_flower.py --dataset mnist --iid qty --epochs 2 --num_users 10 --frac 0.2 --gpu -1 --dp_mechanism no_dp --defense none
```

## Notes

The original project uses a single Python loop where all clients, attacker coordination, and defenses share process state. The Flower conversion keeps the local training and defense code but moves orchestration into Flower clients and a custom Flower strategy.

Implemented in the Flower path:

- normal federated training
- existing local DP training classes
- weighted/unweighted FedAvg-style aggregation through `models/Fed.py`
- existing defense hooks: DeepSight, Krum, Flame, FLShield, FreqFed, Mesas
- server-side evaluation with the original test helpers

Important behavioral difference:

- In the original script, colluding attackers are coordinated inside the server loop after local training. In Flower, clients return updates independently, so the exact post-round collusion rewrite from `BD_Attack_Collusion.py` is not reproduced yet. Attacker clients are marked with `is_attacker` and use attacker-mode local training, but exact RING collusion coordination should be implemented as an additional server-side pre-aggregation transform in `RingStrategy.aggregate_fit` if you need bit-for-bit experimental equivalence.
