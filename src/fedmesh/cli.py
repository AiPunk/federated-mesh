"""``fedmesh run``: the whole mesh, from source systems to the published catalog."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml
from dclite.contract import Contract
from dclite.lint import lint_all

from . import domain, federation, governance, site

REPO_URL = "https://github.com/AiPunk/federated-mesh"


def run(repo: Path, out: Path, seed: int = 0) -> dict:
    cfg = yaml.safe_load((repo / "mesh.yaml").read_text(encoding="utf-8"))
    names = list(cfg["domains"])
    companies = {d: cfg["domains"][d]["company"] for d in names}

    # 1. Governance first: contracts must satisfy the group policies
    interface = Contract.from_yaml(repo / cfg["interface"])
    contracts = [interface] + [Contract.from_yaml(repo / "domains" / d / "contract.yaml") for d in names]
    blocking = [f for f in lint_all(contracts) if f.level == "error"]
    for f in blocking:
        print(f)
    if blocking:
        raise SystemExit("contract policies violated, stopping")
    print(f"contracts: {len(contracts)} checked, policies ok")

    # 2. Each company builds its vault and publishes its product
    results = {}
    for d in names:
        r = domain.build(d, repo, out, seed=seed)
        results[d] = r
        print(f"{companies[d]:<20} vault {sum(r.vault_counts.values()):>5} rows -> product {r.rows:>5} rows, "
              f"{'valid' if r.report.passed else 'INVALID'}")
        if not r.report.passed:
            print(r.report.summary())
            raise SystemExit(f"data product of {d} violates its contract, stopping")

    # 3. Federated training on the published products
    f = cfg["federation"]
    fed = federation.train({d: results[d].product_path for d in names}, rounds=f["rounds"],
                           local_epochs=f["local_epochs"], prox_mu=f["prox_mu"],
                           test_share=f["test_share"], repeats=f.get("repeats", 20), seed=seed)
    print(f"\n{'company':<20}{'claims':>8}{'fraud':>7}{'local':>8}{'federated':>11}")
    for d in names:
        print(f"{companies[d]:<20}{fed.n_claims[d]:>8}{fed.n_fraud[d]:>7}"
              f"{fed.auc_local[d]:>8.3f}{fed.auc_federated[d]:>11.3f}")

    # 4. AI Act pre-classification and documentation of the model
    model_dir = out / "site" / "model"
    ai_act, docs = governance.document(repo, model_dir, fed)
    print(f"\nAI Act pre-classification of the fraud model: {ai_act.level}")

    # 5. Publish catalog, results and documentation
    index = site.build(out / "site", contracts, {r.report.contract: r.report.to_dict() for r in results.values()},
                       fed, companies, {d: results[d].vault_counts for d in names}, f["rounds"], docs,
                       cfg["group"], REPO_URL)
    print(f"site written to {index}")

    summary = {
        "auc_local": fed.auc_local, "auc_federated": fed.auc_federated, "auc_central": fed.auc_central,
        "claims": fed.n_claims, "fraud": fed.n_fraud, "ai_act_level": ai_act.level,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="fedmesh", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the whole mesh")
    r.add_argument("--repo", type=Path, default=Path("."))
    r.add_argument("--out", type=Path, default=Path("build"))
    r.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.out.exists():
        shutil.rmtree(a.out)
    run(a.repo, a.out, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
