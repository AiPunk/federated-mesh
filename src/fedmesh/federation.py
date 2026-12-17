"""Federated learning across the published data products.

The coordinator never sees rows. It receives two kinds of messages:

1. summary statistics (count, sum, sum of squares per feature) to agree on a
   common feature scaling, and
2. weight updates during training (FedProx via federated-learning-demo).

This is a single-process simulation: the separation is in the code path,
not in the network. Real deployments add secure aggregation, signed code at
each site and audit logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
from fldemo import model as lr
from fldemo.data import Site
from fldemo.federated import FedConfig, centralised, federated, local_only

CHANNELS = ["online", "agent", "phone", "mail"]
FEATURES = ["log_delay", "log_policy_age", "log_amount", "prior_claims_3y", "text_flags"] + [
    f"channel_{c}" for c in CHANNELS
]


def features(product: Path) -> tuple[np.ndarray, np.ndarray]:
    """Turn one published product (Parquet) into a feature matrix, inside the domain."""
    rows = duckdb.sql(f"""
        SELECT LN(1 + reporting_delay_days), LN(1 + policy_age_days), LN(GREATEST(amount_vs_median, 0.001)),
               prior_claims_3y, text_flags,
               {", ".join(f"CAST(channel = '{c}' AS DOUBLE)" for c in CHANNELS)},
               is_fraud
        FROM read_parquet('{product.as_posix()}') ORDER BY claim_key
    """).fetchnumpy()
    cols = list(rows.values())
    X = np.column_stack([np.asarray(c, dtype=float) for c in cols[:-1]])
    return X, np.asarray(cols[-1], dtype=float)


@dataclass
class Node:
    """A company taking part in the federation."""
    name: str
    X: np.ndarray
    y: np.ndarray

    def stats(self) -> tuple[int, np.ndarray, np.ndarray]:
        return len(self.y), self.X.sum(axis=0), (self.X ** 2).sum(axis=0)


def global_scaler(nodes: list[Node]) -> tuple[np.ndarray, np.ndarray]:
    """Federated mean and standard deviation from summary statistics only."""
    n = sum(s[0] for s in (node.stats() for node in nodes))
    total = sum(node.stats()[1] for node in nodes)
    total_sq = sum(node.stats()[2] for node in nodes)
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 1e-12))
    return mean, std


def split(node: Node, mean, std, test_share: float, rng: np.random.Generator) -> Site:
    """Stratified train/test split inside the domain."""
    Z = (node.X - mean) / std
    test = np.zeros(len(node.y), dtype=bool)
    for label in (0, 1):
        idx = np.flatnonzero(node.y == label)
        test[rng.choice(idx, size=max(1, round(test_share * len(idx))), replace=False)] = True
    return Site(node.name, Z[~test], node.y[~test], Z[test], node.y[test])


@dataclass
class FederationResult:
    domains: list[str]
    n_claims: dict[str, int]
    n_fraud: dict[str, int]
    auc_local: dict[str, float]
    auc_federated: dict[str, float]
    auc_central: dict[str, float]
    curve: list[float]
    weights: dict[str, float]
    repeats: int


def train(products: dict[str, Path], rounds: int = 40, local_epochs: int = 2, prox_mu: float = 0.05,
          test_share: float = 0.3, repeats: int = 20, seed: int = 0) -> FederationResult:
    """Train local, federated and (as a benchmark) centralised models.

    Results are averaged over ``repeats`` random train/test splits, because the
    smallest company has only a handful of confirmed fraud cases.
    """
    nodes = [Node(name, *features(path)) for name, path in products.items()]
    mean, std = global_scaler(nodes)
    names = [n.name for n in nodes]
    acc = {k: {n: [] for n in names} for k in ("local", "fed", "central")}
    curves, weights = [], []

    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        sites = [split(node, mean, std, test_share, rng) for node in nodes]
        local = local_only(sites, epochs=60, lr=0.05)
        fed, hist = federated(sites, FedConfig(rounds=rounds, local_epochs=local_epochs, lr=0.05,
                                               prox_mu=prox_mu, seed=seed + r))
        central = centralised(sites, epochs=60, lr=0.05)
        for s, w_local in zip(sites, local, strict=True):
            acc["local"][s.name].append(lr.auc(w_local, s.X_test, s.y_test))
            acc["fed"][s.name].append(lr.auc(fed, s.X_test, s.y_test))
            acc["central"][s.name].append(lr.auc(central, s.X_test, s.y_test))
        curves.append(hist.auc)
        weights.append(fed)

    mean_of = lambda d: {k: float(np.nanmean(v)) for k, v in d.items()}  # noqa: E731
    w = np.mean(weights, axis=0)
    return FederationResult(
        domains=names,
        n_claims={n.name: len(n.y) for n in nodes},
        n_fraud={n.name: int(n.y.sum()) for n in nodes},
        auc_local=mean_of(acc["local"]), auc_federated=mean_of(acc["fed"]),
        auc_central=mean_of(acc["central"]),
        curve=list(np.mean(curves, axis=0)),
        weights=dict(zip(FEATURES + ["intercept"], map(float, w), strict=True)),
        repeats=repeats,
    )
