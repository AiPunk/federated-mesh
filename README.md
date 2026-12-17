# federated-mesh

**Three insurers of one group, three data products, one fraud model, and not
a single claim leaves its company.**

German supervisory law requires life and substitutive health insurance to be
run by separate companies (§ 8 Abs. 4 VAG), and the GDPR knows no group
privilege. An insurance group therefore cannot simply pool its claims data,
even when the same fraud patterns show up in every line of business.

That is exactly the situation where **data mesh** and **federated learning**
fit together: each company owns its data and publishes it as a product under
a shared contract, and a model learns across all products without moving
rows. This repository builds the whole chain from five small, independent
libraries:

| Step | Library | What it does here |
|---|---|---|
| 1 | [vaultgen](https://github.com/AiPunk/vaultgen) | Each company loads its own source system into its own Data Vault |
| 2 | [pseudonymize-de](https://github.com/AiPunk/pseudonymize-de) | Names and phone numbers in claim notes are replaced before publishing |
| 3 | [data-contracts-lite](https://github.com/AiPunk/data-contracts-lite) | Group policies, interface conformance and data validation of every product |
| 4 | [federated-learning-demo](https://github.com/AiPunk/federated-learning-demo) | FedProx across the three products |
| 5 | [ai-act-docs](https://github.com/AiPunk/ai-act-docs) | AI Act pre-classification, model card and documentation of the result |

**Live catalog:** https://aipunk.github.io/federated-mesh/ (rebuilt by GitHub
Actions on every push).

![Catalog](docs/catalog.png)

## Architecture

```mermaid
flowchart LR
    subgraph L["Example Leben AG"]
        L1[(core system)] --> L2[Data Vault] --> L3[[data product]]
    end
    subgraph K["Example Kranken AG"]
        K1[(core system)] --> K2[Data Vault] --> K3[[data product]]
    end
    subgraph S["Example Sach AG"]
        S1[(core system)] --> S2[Data Vault] --> S3[[data product]]
    end
    I{{"interface claims-fraud-features@1<br/>+ group policies"}}
    I -. contract .- L3 & K3 & S3
    L3 -- weights only --> F((federated<br/>training))
    K3 -- weights only --> F
    S3 -- weights only --> F
    F --> M[fraud model<br/>+ AI Act docs]
```

Everything inside a company box stays in that company's folder and DuckDB
file: source extract, vault history, raw notes and the pseudonym mapping.
Only the product, its contract and model updates cross the border.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
fedmesh run --out build
```

Then open `build/site/index.html`. A run takes a few seconds:

```
contracts: 4 checked, policies ok
Example Leben AG     vault  1450 rows -> product   150 rows, valid
Example Kranken AG   vault  4828 rows -> product  1076 rows, valid
Example Sach AG      vault  3541 rows -> product   647 rows, valid

company               claims  fraud   local  federated
Example Leben AG         150      9   0.796      0.829
Example Kranken AG      1076     89   0.859      0.861
Example Sach AG          647     53   0.891      0.874

AI Act pre-classification of the fraud model: minimal
```

![Learning curve](docs/learning_curve.png)

## What the run shows

* **Heterogeneous sources, one interface.** The three companies have
  different core systems, column names and vocabularies ("Makler",
  "Hotline", "Agentur"). Each maps its own data to
  [`claims-fraud-features@1`](platform/interfaces/claims-fraud-features.yaml)
  in its own SQL ([leben](domains/leben/product.sql),
  [kranken](domains/kranken/product.sql), [sach](domains/sach/product.sql)).
  The interface also fixes semantics, for example that claim amounts are
  relative to the median of the same line, so that no company has to reveal
  its absolute claim levels.
* **Governance as code.** Before anything runs, all contracts are checked
  against the group policies: owner, key, no direct personal data, declared
  purpose, conformance to the interface. Every product is validated against
  its contract before it may be used for training. A violation stops the run.
* **Privacy in the product, not as an afterthought.** Claim notes are
  pseudonymised with names taken from the company's own master data, and a
  check refuses to publish if a policyholder's name is still in the text.
  Claim keys are salted hashes that only the owning company can resolve.
* **Honest results.** The smallest company gains clearly (+0.03 AUC), the
  largest stays where it was, and Example Sach AG loses a little (-0.02),
  because the joint model also fits the others. Whether a company takes part
  on these terms is a decision for the group's data governance, and the
  numbers make that discussion concrete.
* **Regulation included.** The model is classified with ai-act-docs:
  insurance fraud detection is not an Annex III use case, so the result is
  "minimal risk". The documentation is generated anyway, and it states that
  claims are never rejected automatically (GDPR Art. 22).

## What this is not

* **Not the organisational part of data mesh.** Domain ownership, team
  topology and incentives are the hard part, and no repository can show them.
  This shows the technical platform that makes them workable.
* **Not a production federated system.** Training is simulated in one
  process. Real deployments add secure aggregation, signed code at each site,
  network isolation and audit logs.
* **Synthetic data.** All companies, people, numbers and texts are made up.

## Repository layout

```
mesh.yaml                         companies and federation settings
platform/interfaces/              the shared interface contract
platform/governance/              AI Act description of the fraud model
domains/<company>/vault.yaml      Data Vault model (vaultgen)
domains/<company>/product.sql     vault -> data product mapping
domains/<company>/contract.yaml   product contract (data-contracts-lite)
src/fedmesh/                      orchestration, federation, site
```

## Background

I have designed Data Mesh and Data Vault architectures for insurers and led
federated learning projects with pharmaceutical companies and hospital
networks. The legal separation of insurance lines is the example I use most
often to explain why the two ideas belong together. This repository contains
no code or data from client projects.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
```

## License

MIT
