<!-- FILE: README.md -->
# CybersecurityEDA

**Exploratory Data Analysis of Cyber Attacks, Network Traffic & Behavioral Patterns**

A capstone-grade pipeline that ingests the ten CSE-CIC-IDS2018 daily
captures, builds three complementary machine-learning models (a FlowLang
NLP classifier, a CNN-LSTM + autoencoder deep stack, and an ANN), fuses
them with a declarative rule engine and an unsupervised anomaly layer
into a hybrid 0–100 risk score, and surfaces everything through a
professional Streamlit dashboard and a FastAPI inference service.

---

## Highlights

- **All ten files, always.** Every pipeline stage validates that the
  ten raw CSVs are present and produces an ingest-audit table proving it.
- **Three models + a fusion engine.** NLP (FlowLang linear ensemble),
  deep (CNN-LSTM + benign autoencoder), ANN (sklearn + Keras), fused by
  `src/hybrid/fusion.py` into `BENIGN / SUSPICIOUS / MALICIOUS` verdicts.
- **Every chart explained.** Each figure on the dashboard carries an
  "About this chart" expander sourced from
  `dashboard/components/explainers.py`; the PDF report reuses the same
  text.
- **Every flow labelled.** Predictions render as a short packet tag
  (`ddos-malicious-pkt`, `benign-pkt`, …) per ADR-006.
- **Reproducible.** Every stage is seeded from `config/config.yaml`;
  every artifact carries its git commit, dataset-manifest SHA, and
  metrics sidecar.
- **Interpretable.** SHAP / LIME attributions, top-n-gram tokens, MITRE
  ATT&CK technique IDs, and a 3–5 sentence narrative per prediction.

---

## Quickstart (5 minutes on a laptop)

```bash
# 1. Clone.
git clone <repo-url> CybersecurityEDA
cd CybersecurityEDA

# 2. Create a Python 3.11 venv.
py -3.11 -m venv .venv                       # Windows
# python3.11 -m venv .venv                   # macOS / Linux
.venv\Scripts\Activate.ps1                   # Windows PowerShell
# source .venv/bin/activate                  # macOS / Linux

# 3. Install pinned dependencies.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Verify the environment.
python --version                             # must print 3.11.x
python -c "import pandas; print(pandas.__version__)"   # must print 2.x.x

# 5. Place the ten raw CSVs in data/raw/.
(Get-ChildItem data\raw\ -Filter *.csv).Count   # Windows → must print 10
# ls data/raw/*.csv | wc -l                     # macOS/Linux → must print 10

# 6. Run the pipeline end-to-end.
python pipelines/01_ingest.py
python pipelines/02_clean.py
python pipelines/03_eda.py
python pipelines/04_features.py
python pipelines/05_train_nlp.py
python pipelines/06_train_deep.py   # may exit non-zero if TensorFlow absent — OK
python pipelines/07_train_ann.py
python pipelines/08_evaluate.py
python pipelines/09_export_artifacts.py

# 7. Launch the API and dashboard.
uvicorn api.main:app --host 127.0.0.1 --port 8000 &
streamlit run dashboard/app.py