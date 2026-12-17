"""AI Act pre-classification and documentation of the trained model."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from aiactdocs.classify import Result, classify
from aiactdocs.render import render_all

from .federation import FederationResult


def document(repo: Path, out: Path, fed: FederationResult) -> tuple[Result, list[Path]]:
    spec = yaml.safe_load((repo / "platform" / "governance" / "fraud-model.system.yaml").read_text("utf-8"))
    spec["model"]["metrics"] = [
        {"name": "AUC federated", "value": f"{fed.auc_federated[d]:.3f}", "dataset": f"{d}, held-out claims"}
        for d in fed.domains
    ] + [
        {"name": "AUC local only", "value": f"{fed.auc_local[d]:.3f}", "dataset": f"{d}, held-out claims"}
        for d in fed.domains
    ]
    spec["documentation"]["development"]["validation_and_testing"] = (
        f"Mean over {fed.repeats} stratified splits per company. "
        + "; ".join(f"{d}: {fed.n_claims[d]} claims, {fed.n_fraud[d]} confirmed fraud" for d in fed.domains)
    )
    return classify(spec), render_all(spec, out, today=date.today())
