"""Synthetic source systems of three insurers. Every name, number and text is made up.

Each company has its own schema, column names and vocabulary, as real core
systems do. What they share is the underlying fraud pattern, so that a jointly
trained model can learn more than any single company could on its own.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

FIRST = ["Anna", "Lukas", "Sophie", "Maximilian", "Marie", "Jonas", "Lea", "Felix", "Hannah", "Paul",
         "Katharina", "Florian", "Johanna", "Tobias", "Theresa", "Matthias", "Franziska", "Stefan"]
LAST = ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Wagner", "Becker", "Hoffmann", "Koch",
        "Bauer", "Richter", "Klein", "Wolf", "Huber", "Gruber", "Maier", "Zimmermann", "Hartmann"]
RISK_PHRASES = ["bar bezahlt", "keine Zeugen", "Rechnung folgt", "kurz nach Vertragsbeginn",
                "Beleg verloren", "neu gekauft"]
TODAY = date(2026, 12, 1)


@dataclass(frozen=True)
class Profile:
    """How a company's claims look. Shared: the fraud pattern. Different: everything else."""
    policies: int
    claims_per_policy: float
    base_logit: float
    median_amount: float
    delay_scale: float
    channels: dict[str, float]   # source vocabulary -> probability
    risky_channel: str


PROFILES = {
    "leben": Profile(500, 0.7, -4.0, 25000, 20, {"Makler": 0.6, "Ausschließlichkeit": 0.3, "Telefon": 0.1}, "Telefon"),
    "kranken": Profile(800, 2.0, -4.6, 450, 45, {"App": 0.55, "Post": 0.3, "Hotline": 0.15}, "Hotline"),
    "sach": Profile(800, 1.4, -3.8, 2200, 6, {"online": 0.45, "Agentur": 0.35, "Telefon": 0.2}, "Telefon"),
}


def fraud_probability(policy_age_days: int, delay_days: int, amount_ratio: float,
                      prior: int, risky_channel: bool, base: float) -> float:
    z = (base
         - 0.9 * (math.log1p(policy_age_days) - 6.0)
         + 0.5 * (math.log1p(delay_days) - 2.5)
         + 0.9 * math.log(max(amount_ratio, 1e-3))
         + 0.5 * prior
         + 0.6 * risky_channel)
    return 1 / (1 + math.exp(-z))


def describe(rng: random.Random, domain: str, holder: str, fraud: bool) -> str:
    """A short free-text note with personal data and, for fraud cases, more risk phrases."""
    k = sum(rng.random() < (0.22 if fraud else 0.06) for _ in range(3))
    phrases = rng.sample(RISK_PHRASES, k)
    phone = f"0{rng.randint(30, 9999)} {rng.randint(100000, 9999999)}"
    opening = {
        "leben": f"Leistungsantrag von Frau {holder} eingegangen.",
        "kranken": f"Erstattungsantrag Herr {holder}, Rückfragen unter {phone}.",
        "sach": f"Schadenmeldung durch {holder}, telefonisch erreichbar unter {phone}.",
    }[domain]
    middle = " ".join(f"Hinweis: {p}." for p in phrases)
    return f"{opening} {middle}".strip()


def generate(domain: str, seed: int = 0) -> dict[str, list[dict]]:
    """Return the source tables of one company as lists of rows."""
    p = PROFILES[domain]
    rng = random.Random(f"{domain}-{seed}")
    channels, weights = zip(*p.channels.items(), strict=True)
    policies, claims = [], []
    for i in range(p.policies):
        holder = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        start = TODAY - timedelta(days=rng.randint(30, 3650))
        sum_insured = round(p.median_amount * rng.uniform(8, 40), -2)
        channel = rng.choices(channels, weights)[0]
        policies.append(dict(id=f"{domain[:1].upper()}{i:06d}", holder=holder, start=start,
                             sum_insured=sum_insured, channel=channel))
        n_claims = min(5, int(rng.expovariate(1 / p.claims_per_policy)))
        event = start
        history: list[date] = []
        for j in range(n_claims):
            event = event + timedelta(days=int(rng.expovariate(1 / 240)) + 1)
            if event >= TODAY:
                break
            delay = int(rng.expovariate(1 / p.delay_scale))
            amount = round(p.median_amount * rng.lognormvariate(0, 0.9), 2)
            prior = sum(1 for d in history if (event - d).days <= 3 * 365)
            prob = fraud_probability((event - start).days, delay, amount / p.median_amount,
                                     prior, channel == p.risky_channel, p.base_logit)
            fraud = rng.random() < prob
            claims.append(dict(id=f"{policies[-1]['id']}-{j + 1}", policy=policies[-1]["id"],
                               event=event, reported=event + timedelta(days=delay), amount=amount,
                               text=describe(rng, domain, holder, fraud), fraud=int(fraud)))
            history.append(event)
    return _to_source_schema(domain, policies, claims)


def _to_source_schema(domain: str, policies: list[dict], claims: list[dict]) -> dict[str, list[dict]]:
    if domain == "leben":
        return {
            "vertraege": [dict(vertragsnr=p["id"], versicherungsnehmer=p["holder"], beginn=p["start"],
                               versicherungssumme=p["sum_insured"], vertriebsweg=p["channel"]) for p in policies],
            "leistungsfaelle": [dict(leistungsnr=c["id"], vertragsnr=c["policy"], ereignis=c["event"],
                                     eingang=c["reported"], betrag=c["amount"], schilderung=c["text"],
                                     betrug_bestaetigt=c["fraud"]) for c in claims],
        }
    if domain == "kranken":
        return {
            "policen": [dict(police_id=p["id"], versicherte_person=p["holder"], vertragsbeginn=p["start"],
                             kanal=p["channel"]) for p in policies],
            "erstattungen": [dict(erstattung_id=c["id"], police_id=c["policy"], behandlung=c["event"],
                                  eingang=c["reported"], rechnungsbetrag=c["amount"], notiz=c["text"],
                                  sius_befund=("Betrug" if c["fraud"] else "unauffällig")) for c in claims],
        }
    return {
        "policen": [dict(policennr=p["id"], kunde=p["holder"], beginn=p["start"],
                         sparte=random.Random(p["id"]).choice(["Kfz", "Hausrat"]),
                         versicherungssumme=p["sum_insured"], meldeweg=p["channel"]) for p in policies],
        "schaeden": [dict(schadennr=c["id"], policennr=c["policy"], schadentag=c["event"],
                          gemeldet_am=c["reported"], schadenhoehe=c["amount"], beschreibung=c["text"],
                          betrug=("J" if c["fraud"] else "N")) for c in claims],
    }


def write_csv(tables: dict[str, list[dict]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with open(folder / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
