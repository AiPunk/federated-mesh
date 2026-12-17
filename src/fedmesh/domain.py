"""One company's side of the mesh: source system -> Data Vault -> data product.

Everything here runs inside the company. Its DuckDB file, the vault, the raw
descriptions and the pseudonym mapping never leave the domain folder. What a
domain publishes is the product table and its contract.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import duckdb
from dclite.contract import Contract
from dclite.validate import Report, validate
from pseudonymize_de import Pseudonymizer
from vaultgen.model import VaultModel
from vaultgen.runner import counts, run, stage_csv

from .synth import RISK_PHRASES, generate, write_csv

PRODUCT_COLUMNS = [
    "claim_key", "reporting_delay_days", "policy_age_days", "amount_vs_median", "prior_claims_3y",
    "channel", "text_flags", "is_fraud", "description_pseudonymized",
]
PHRASE_RE = re.compile("|".join(re.escape(p) for p in RISK_PHRASES), re.I)


@dataclass
class DomainResult:
    name: str
    vault_counts: dict[str, int]
    report: Report
    contract: Contract
    product_path: Path
    rows: int


def build(name: str, repo: Path, out: Path, seed: int = 0,
          load_dts: str = "2026-12-01 06:00:00", salt: str | None = None) -> DomainResult:
    spec = repo / "domains" / name
    work = out / "domains" / name
    write_csv(generate(name, seed), work / "source")

    db = work / f"{name}.duckdb"
    db.unlink(missing_ok=True)
    con = duckdb.connect(str(db))

    model = VaultModel.from_yaml(spec / "vault.yaml")
    stage_csv(con, work / "source")
    run(con, model, load_dts)
    con.execute((spec / "product.sql").read_text(encoding="utf-8"))

    extra = [c for c in _columns(con, "product_raw") if c not in
             {"claim_hk", "description", "holder_name", *PRODUCT_COLUMNS}]
    _publish(con, salt or f"demo-salt-{name}", extra, work)

    contract = Contract.from_yaml(spec / "contract.yaml")
    report = validate(contract, "", con=con, table="product")
    product_path = work / "product.parquet"
    con.execute(f"COPY product TO '{product_path.as_posix()}' (FORMAT parquet)")
    rows = con.execute("SELECT COUNT(*) FROM product").fetchone()[0]
    vault = counts(con, model)
    con.close()
    return DomainResult(name, vault, report, contract, product_path, rows)


def _publish(con, salt: str, extra: list[str], work: Path) -> None:
    """Pseudonymise free text, derive text flags, salt the key, write table ``product``."""
    pseudo = Pseudonymizer()
    # names from the company's own master data are masked wherever they appear
    names = [r[0] for r in con.execute("SELECT DISTINCT holder_name FROM product_raw").fetchall()]
    pseudo.add_known("PERSON", names)
    rows = con.execute("SELECT claim_hk, description, holder_name FROM product_raw").fetchall()
    masked = []
    for hk, text, holder in rows:
        clean = pseudo.mask(text or "")
        if holder and holder.split()[-1] in clean:
            raise RuntimeError(f"personal data left in a description of {work.name}, not publishing")
        key = hashlib.sha256(f"{salt}:{hk}".encode()).hexdigest()[:24]
        masked.append((hk, key, clean, len(PHRASE_RE.findall(clean))))
    pseudo.save(work / "pseudonym-map.json")  # stays inside the domain

    con.execute("CREATE OR REPLACE TEMP TABLE _masked (claim_hk VARCHAR, claim_key VARCHAR, "
                "description_pseudonymized VARCHAR, text_flags INTEGER)")
    con.executemany("INSERT INTO _masked VALUES (?, ?, ?, ?)", masked)
    extra_sql = "".join(f", r.{c}" for c in extra)
    con.execute(f"""
        CREATE OR REPLACE TABLE product AS
        SELECT m.claim_key, CAST(r.reporting_delay_days AS INTEGER) AS reporting_delay_days,
               CAST(r.policy_age_days AS INTEGER) AS policy_age_days,
               CAST(r.amount_vs_median AS DOUBLE) AS amount_vs_median,
               CAST(r.prior_claims_3y AS INTEGER) AS prior_claims_3y, r.channel, m.text_flags,
               CAST(r.is_fraud AS INTEGER) AS is_fraud, m.description_pseudonymized{extra_sql}
        FROM product_raw r JOIN _masked m USING (claim_hk)
    """)


def _columns(con, table: str) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
