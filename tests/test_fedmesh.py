import json
import re
from pathlib import Path

import duckdb
import pytest

from fedmesh import cli
from fedmesh.synth import FIRST, LAST, generate

REPO = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    out = tmp_path_factory.mktemp("build")
    summary = cli.run(REPO, out)
    return out, summary


def test_each_company_has_its_own_schema():
    assert set(generate("leben")) == {"vertraege", "leistungsfaelle"}
    assert set(generate("kranken")) == {"policen", "erstattungen"}
    assert set(generate("sach")) == {"policen", "schaeden"}
    assert generate("sach", seed=1) == generate("sach", seed=1)


def test_products_are_valid_and_contain_no_names(build):
    out, _ = build
    names = re.compile("|".join(rf"\b{n}\b" for n in FIRST + LAST))
    for d in ("leben", "kranken", "sach"):
        rel = duckdb.sql(f"SELECT * FROM read_parquet('{(out / 'domains' / d / 'product.parquet').as_posix()}')")
        assert "holder_name" not in rel.columns
        texts = [r[0] for r in rel.select("description_pseudonymized").fetchall()]
        assert not [t for t in texts if names.search(t)]


def test_smallest_company_gains_most(build):
    _, s = build
    gain = {d: s["auc_federated"][d] - s["auc_local"][d] for d in s["auc_local"]}
    assert max(gain, key=gain.get) == "leben"
    assert gain["leben"] > 0.01


def test_site_and_governance(build):
    out, s = build
    site = out / "site"
    for page in ["index.html", "results.html", "model/model_card.html", "model/technical_documentation.html"]:
        assert (site / page).exists(), page
    assert s["ai_act_level"] == "minimal"
    assert not any(site.rglob("*.duckdb")) and not any(site.rglob("pseudonym-map.json"))
    assert json.loads((out / "summary.json").read_text())["claims"]["kranken"] > 500
