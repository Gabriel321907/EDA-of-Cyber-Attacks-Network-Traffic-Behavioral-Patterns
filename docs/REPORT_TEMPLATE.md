<!-- FILE: docs/REPORT_TEMPLATE.md -->
# Capstone Report Template — CybersecurityEDA

**Project:** Exploratory Data Analysis of Cyber Attacks, Network Traffic & Behavioral Patterns
**Dataset:** CSE-CIC-IDS2018 (Canadian Institute for Cybersecurity)
**Deliverables:** EDA gallery, three ML models (NLP, deep, ANN), hybrid
fusion engine, professional dashboard, FastAPI inference service.

This is the report skeleton. Fill each section from the artifacts produced
by the pipelines; the pointers in `[…]` show the authoritative source.
Every claim about numbers should be reproducible by re-running the
pipeline and reading the referenced file.

---

## 1. Abstract

> *One paragraph, 150–200 words. Summarise the goal (EDA of network
> traffic and behavioural patterns), the three models, the hybrid fusion
> engine, and the headline results (macro-F1 of the best model, coverage of
> the ten attack families, latency of the deployed service). Cite the
> final numbers from `[artifacts/reports/model_summary.json]`.*

**Template:**

> This capstone explores the CSE-CIC-IDS2018 dataset using three
> complementary machine-learning models — a FlowLang linear classifier, a
> CNN-LSTM sequence model, and an ANN tabular model — combined by a hybrid
> fusion engine that also incorporates rule-based detection and an
> unsupervised autoencoder anomaly layer. The dataset contains ~16 M
> network flows across eight attack families (benign, brute force, DoS,
> DDoS, web, infiltration, botnet, heartbleed) distributed across ten
> daily captures. Our exploratory analysis surfaces the distinctive
> per-family signature profiles and the temporal distribution of each
> attack campaign. The deep model achieves the highest macro-F1
> (__X.XXX__) on the held-out validation split, the ANN the fastest
> inference (__X__ ms p95), and the hybrid engine produces a
> 0–100 composite risk score with a per-layer attribution that satisfies
> our interpretability requirement. All three models, the fusion engine,
> and the dashboard are packaged in a reproducible repository with a
> CI-ready test suite.

---

## 2. Introduction

### 2.1 Problem statement

Network intrusion detection must contend with a rapidly changing threat
landscape: an attack observed on Monday rarely looks like the attack
observed on Friday. The CSE-CIC-IDS2018 dataset captures this diversity
across ten daily captures with seven attack families plus benign traffic.
This project asks: *can a hybrid system — combining supervised models
with rule-based and unsupervised signals — detect all families with
actionable explanations?*

### 2.2 Objectives

1. Produce a full EDA of all ten files, with per-family signatures and
   temporal patterns.
2. Build three complementary ML models: FlowLang (NLP), CNN-LSTM +
   autoencoder (deep), and ANN (tabular).
3. Fuse their outputs with a declarative rule engine and an anomaly layer
   into a single verdict with a 0–100 risk score.
4. Deploy the ensemble behind a FastAPI service and a Streamlit
   dashboard, both reproducible.

### 2.3 Contributions

- A complete ingestion + cleaning + feature-selection pipeline that
  handles the schema traps of CICFlowMeter (BOM, dirty labels, string
  `Infinity` / `NaN`, duplicate headers).
- Three independently evaluated models and a documented hybrid fusion.
- A professional dashboard with per-chart explanations, per-flow feature
  attribution, and a live-monitor page with drift detection.
- A reproducible test suite (`pytest tests/`) and a Docker Compose
  deployment.

---

## 3. Dataset

See `[docs/DATASET.md]` for the full description. Include:

- The ten-file manifest table (file → scenarios → rows → sha256).
  Generate with:

  ```bash
  python -c "import json; m=json.load(open('data/samples/manifest.json')); \
  [print(f'{e[\"basename\"]:60s} {e[\"rows_total\"]:>10,} {e[\"sha256\"][:16]}') for e in m['files']]"