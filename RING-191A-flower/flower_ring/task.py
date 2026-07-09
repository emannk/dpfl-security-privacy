"""Shared task utilities for running RING with Flower.

This module keeps model construction, dataset partitioning, parameter conversion,
and local evaluation in one place so the Flower client and server can share the
same behavior as the original BD_Attack_Collusion.py experiment driver.
"""
from __future__ import annotations

import os
import pickle
from collections import OrderedDict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from utils.sampling import (
    mnist_noniid_qty,
    mnist_noniid_dirichlet,
    mnist_noniid_prob,
    cifar10_noniid_qty,
    cifar10_noniid_prob,
    cifar10_noniid_dirichlet,
    fmnist_noniid_qty,
    fmnist_noniid_dirichlet,
    fmnist_noniid_prob,
    sent140_dir,
    sent140_qty,
    sent140_prob,
    cifar100_noniid_qty,
    cifar100_noniid_dirichlet,
)
from models.Nets import CNNMnist, CNNCifar_ResNet18, FastTextBinary
from models.test import test_img, test_txt, test_bd, test_bd_txt
from models.MnistBackdoor import Mnist_bd, Cifar_bd, Cifar100_bd

_PREFIX = "_module."


class Sent140ArrayDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def configure_device(args):
    args.device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu != -1 else "cpu"
    )
    return args.device


def strip_prefix_dict(sd, prefix: str = _PREFIX):
    return OrderedDict((k[len(prefix):] if k.startswith(prefix) else k, v) for k, v in sd.items())


def build_model(args):
    if args.model == "cnn" and args.dataset in ("cifar", "cifar100"):
        args.num_channels = 3
        if args.dataset == "cifar":
            args.num_classes = 10
        elif args.dataset == "cifar100":
            args.num_classes = 100
        return CNNCifar_ResNet18(args=args).to(args.device)
    if args.model == "cnn" and args.dataset in ("mnist", "fashion-mnist"):
        args.num_channels = 1
        return CNNMnist(args=args).to(args.device)
    if args.dataset == "sent140":
        return FastTextBinary(args.vocabSize).to(args.device)
    raise ValueError(f"Unsupported model/dataset combination: {args.model}/{args.dataset}")


def get_model_keys(model: torch.nn.Module) -> List[str]:
    return list(strip_prefix_dict(model.state_dict()).keys())


def get_parameters(model: torch.nn.Module) -> List[np.ndarray]:
    state = strip_prefix_dict(model.state_dict())
    return [val.detach().cpu().numpy() for _, val in state.items()]


def set_parameters(model: torch.nn.Module, parameters: Sequence[np.ndarray]) -> None:
    keys = get_model_keys(model)
    if len(keys) != len(parameters):
        raise ValueError(f"Expected {len(keys)} parameter arrays, got {len(parameters)}")
    state_dict = OrderedDict()
    for key, value in zip(keys, parameters):
        state_dict[key] = torch.tensor(value, device=args_device(model))
    model.load_state_dict(state_dict, strict=True)


def args_device(model: torch.nn.Module):
    return next(model.parameters()).device


def parameters_to_state_dict(model: torch.nn.Module, parameters: Sequence[np.ndarray]):
    keys = get_model_keys(model)
    return OrderedDict((k, torch.tensor(v, device=args_device(model))) for k, v in zip(keys, parameters))


def state_dict_to_parameters(state_dict) -> List[np.ndarray]:
    return [value.detach().cpu().numpy() for value in strip_prefix_dict(state_dict).values()]


def get_update(local_state, global_state):
    update = OrderedDict()
    for key, value in local_state.items():
        base = global_state[key]
        if value.device != base.device:
            base = base.to(value.device)
        update[key] = value - base
    return update


def load_data(args):
    """Load dataset and create the same client partitions as the original script."""
    if args.dataset == "mnist":
        args.num_channels = 1
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        train = datasets.MNIST("./data/mnist/", train=True, download=True, transform=transform)
        test = datasets.MNIST("./data/mnist/", train=False, download=True, transform=transform)
        if args.iid == "qty":
            users = mnist_noniid_qty(train, args.num_users, int(args.thre_labels))
        elif args.iid == "dir":
            users = mnist_noniid_dirichlet(train, args.num_users, args.alpha)
        elif args.iid == "prob":
            users = mnist_noniid_prob(np.array(train.targets), args.num_users, args.num_classes, args.alpha)
        else:
            raise ValueError("Use --iid qty, --iid dir, or --iid prob")
        return train, test, users, {}

    if args.dataset == "fashion-mnist":
        args.num_channels = 1
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        train = datasets.FashionMNIST("./data/fashion-mnist", train=True, download=True, transform=transform)
        test = datasets.FashionMNIST("./data/fashion-mnist", train=False, download=True, transform=transform)
        if args.iid == "qty":
            users = fmnist_noniid_qty(train, args.num_users, int(args.thre_labels))
        elif args.iid == "dir":
            users = fmnist_noniid_dirichlet(train, args.num_users, args.alpha)
        elif args.iid == "prob":
            users = fmnist_noniid_prob(np.array(train.targets), args.num_users, args.num_classes, args.alpha)
        else:
            raise ValueError("Use --iid qty, --iid dir, or --iid prob")
        return train, test, users, {}

    if args.dataset == "cifar":
        args.num_channels = 3
        args.num_classes = 10
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train = datasets.CIFAR10("./data/cifar", train=True, download=True, transform=transform)
        test = datasets.CIFAR10("./data/cifar", train=False, download=True, transform=transform)
        if args.iid == "qty":
            users = cifar10_noniid_qty(train, args.num_users, int(args.thre_labels))
        elif args.iid == "dir":
            users = cifar10_noniid_dirichlet(train, args.num_users, args.alpha)
        elif args.iid == "prob":
            users = cifar10_noniid_prob(np.array(train.targets), args.num_users, args.num_classes, args.alpha)
        else:
            raise ValueError("Use --iid qty, --iid dir, or --iid prob")
        return train, test, users, {}

    if args.dataset == "cifar100":
        args.num_channels = 3
        args.num_classes = 100
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        train = datasets.CIFAR100("./data/cifar100", train=True, download=True, transform=transform)
        test = datasets.CIFAR100("./data/cifar100", train=False, download=True, transform=transform)
        if args.iid == "qty":
            users = cifar100_noniid_qty(train, args.num_users, int(args.thre_labels))
        elif args.iid == "dir":
            users = cifar100_noniid_dirichlet(train, args.num_users, args.alpha)
        else:
            raise ValueError("Use --iid qty or --iid dir for cifar100")
        return train, test, users, {}

    if args.dataset == "sent140":
        args.num_channels = 1
        args.num_classes = 2
        base_dir = "./data/sentiment-140"
        trainX = np.loadtxt(os.path.join(base_dir, "sent140_0.05_0_trainX.np"), dtype=int, delimiter=",")
        trainY = np.loadtxt(os.path.join(base_dir, "sent140_0.05_0_trainY.np"), dtype=int)
        testX = np.loadtxt(os.path.join(base_dir, "sent140_0.05_0_testX.np"), dtype=int, delimiter=",")
        testY = np.loadtxt(os.path.join(base_dir, "sent140_0.05_0_testY.np"), dtype=int)
        vocab = pickle.load(open(os.path.join(base_dir, "vocabGood_0.05_0.pkl"), "rb"))
        args.vocabSize = len(vocab) + 1
        if args.iid == "qty":
            users = sent140_qty(trainY, args.num_users, 2, k_labels=1)
        elif args.iid == "dir":
            users = sent140_dir(trainY, args.num_users, args.alpha, 2)
        elif args.iid == "prob":
            users = sent140_prob(trainY, args.num_users, 2, q=args.alpha)
        else:
            raise ValueError("Use --iid qty, --iid dir, or --iid prob")
        train = Sent140ArrayDataset(trainX, trainY)
        test = Sent140ArrayDataset(testX, testY)
        return train, test, {i: set(v) for i, v in users.items()}, {"testX": testX, "testY": testY}

    raise ValueError(f"Unsupported dataset: {args.dataset}")


def build_backdoor_test(args):
    if not args.attack:
        return None
    if args.dataset == "mnist":
        return Mnist_bd(train=False, poison_ratio=1.0)
    if args.dataset == "cifar":
        return Cifar_bd(train=False, poison_ratio=1.0)
    if args.dataset == "cifar100":
        return Cifar100_bd(train=False, poison_ratio=1.0)
    return None


def evaluate_model(model, dataset_train, dataset_test, args, extras=None):
    model.eval()
    if args.dataset == "sent140":
        acc_t, loss_t = test_txt(model, dataset_test, args)
        metrics = {"accuracy": float(acc_t)}
        if args.attack and extras and "testX" in extras:
            bY = np.zeros(len(extras["testX"]), dtype=int)
            metrics["backdoor_accuracy"] = float(test_bd_txt(model, extras["testX"], bY, args, threshold=0.5, bs=args.bs))
        return float(loss_t), metrics
    acc_t, loss_t = test_img(model, dataset_test, args)
    metrics = {"accuracy": float(acc_t)}
    bd = build_backdoor_test(args)
    if bd is not None:
        metrics["backdoor_accuracy"] = float(test_bd(model, bd, args))
    return float(loss_t), metrics
