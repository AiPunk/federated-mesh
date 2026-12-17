"""The published side: catalog, results page and model documentation."""

from __future__ import annotations

from pathlib import Path

import markdown
from dclite.catalog import render as render_catalog
from jinja2 import Environment, PackageLoader

from .federation import FederationResult

env = Environment(loader=PackageLoader("fedmesh", "templates"), trim_blocks=True, lstrip_blocks=True)


def page(md_text: str, title: str, root: str = "") -> str:
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    return env.get_template("page.html.j2").render(title=title, body=body, root=root)


def build(site: Path, contracts, reports: dict, fed: FederationResult, companies: dict[str, str],
          vaults: dict, rounds: int, model_docs: list[Path], group: str, repo_url: str) -> Path:
    site.mkdir(parents=True, exist_ok=True)
    render_catalog(
        contracts, site, reports, title=f"{group}: data products",
        intro=("Three legally separate insurers publish claim features as data products under one "
               "group interface. A fraud model is trained across all three without moving any row."),
        links=[{"href": "results.html", "label": "Federated results"},
               {"href": "model/model_card.html", "label": "Model card"},
               {"href": "model/technical_documentation.html", "label": "AI Act documentation"},
               {"href": repo_url, "label": "Source on GitHub"}],
    )
    _curve(fed, site / "learning_curve.png")
    md = env.get_template("results.md.j2").render(fed=fed, companies=companies, vaults=vaults, rounds=rounds)
    (site / "results.html").write_text(page(md, "Federated results"), encoding="utf-8")
    (site / "model").mkdir(exist_ok=True)
    for doc in model_docs:
        html = page(doc.read_text(encoding="utf-8"), doc.stem.replace("_", " ").title(), root="../")
        (site / "model" / f"{doc.stem}.html").write_text(html, encoding="utf-8")
    return site / "index.html"


def _curve(fed: FederationResult, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(fed.curve) + 1), fed.curve, color="black", lw=2, label="federated, mean over companies")
    local = sum(fed.auc_local.values()) / len(fed.auc_local)
    ax.axhline(local, color="0.55", ls=":", lw=1.5, label="each company alone, mean")
    ax.set_xlabel("communication round")
    ax.set_ylabel("AUC")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
