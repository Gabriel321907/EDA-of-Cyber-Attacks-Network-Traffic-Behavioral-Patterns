<!-- FILE: docs/MODEL_CARDS.md -->
# Model Cards

This document is the human-readable companion to the JSON model cards
written by `pipelines/08_evaluate.py` (one per model, stored under
`artifacts/reports/model_card_<name>.json`). It explains what each model
is for, where it should not be used, what failure modes are known, and
what to do about them.

The per-model JSON cards are generated automatically from the trained
artifacts and always reflect the *latest* training run. The text below is
the stable companion and does not need to be regenerated when a new
version is trained.

The intent follows the standard model-card structure
(Mitchell et al., 2019): **details → intended use → factors → metrics →
evaluation data → training data → quantitative analyses → ethical
considerations → caveats and recommendations**.

---

## 1. FlowLang linear classifier (`nlp/flowlang_linear`)

### Model details

- **Owner**: CybersecurityEDA capstone, `pipelines/05_train_nlp.py`.
- **Type**: TF-IDF (word 1–2-gram + char_wb 3–5-gram) fed into a
  calibrated SGDClassifier + LinearSVC ensemble, with sigmoid
  calibration and weighted average (0.5 / 0.5).
- **Inputs**: FlowLang token strings, one per flow.
- **Outputs**: Calibrated posterior over canonical attack labels; the
  predicted family is derived via a fixed label → family map.
- **Persistence**: `artifacts/models/nlp/flowlang_linear/<semver>/`.

### Intended use

Classify individual network-flow rows into the canonical CIC-IDS2018
labels. Best suited to **batch triage** and **analyst-assisted review**
where the cost of a false negative is high and the analyst has the time
to review SUSPICIOUS and MALICIOUS verdicts.

### Out of scope

- Not a real-time signature engine.
- Not a substitute for a full NIDS.
- Do not deploy to an unprotected edge without human review of
  SUSPICIOUS and MALICIOUS verdicts.

### Factors

- **Session-level structure is not modelled**: each flow is classified
  independently. An attack that is only visible across several flows
  (e.g. beaconing) needs the deep model.
- **Vocabulary is fixed at training time**: new attack families cannot
  be recognised as such; they are classified as the nearest seen family.
- **Language/notation drift**: if the upstream CICFlowMeter version
  changes the column names, the token vocabulary changes and the model
  must be retrained.

### Metrics

| Metric | Target | Where to find |
|--------|--------|---------------|
| Accuracy | ≥ 0.85 | `model_card_flowlang_linear.json` → `metrics.accuracy` |
| Macro F1 | ≥ 0.80 | `model_card_flowlang_linear.json` → `metrics.macro_f1` |
| Weighted F1 | ≥ 0.85 | `model_card_flowlang_linear.json` → `metrics.weighted_f1` |
| MCC | ≥ 0.75 | `model_card_flowlang_linear.json` → `metrics.mcc` |

Targets are aspirational. The current run's actual values are in the
JSON model card.

### Evaluation data

- **Source**: `data/processed/val.parquet`, produced by
  `pipelines/02_clean.py` + `pipelines/04_features.py`.
- **Split**: stratified 20% holdout from the training pipeline.

### Training data

- **Source**: `data/processed/train.parquet`, produced by
  `pipelines/02_clean.py` + `pipelines/04_features.py`.
- **Sampling**: per-class cap (default 150k rows per class) set in
  `config/config.yaml:ingest.per_class_cap`.

### Known failure modes

1. **Unseen attack families** are classified as the nearest seen
   family. Treat low-confidence predictions (`< 0.55`) as
   "unclassified" and route to human review.
2. **Vocabulary shift** — a large change in feature scale can push many
   tokens into a single bucket and degrade recall. Re-fit FlowLang
   whenever the cleaner scaler is retrained.
3. **Rare labels** (fewer than 500 rows per fold) are poorly calibrated;
   prefer per-class probabilities over the hard label for those
   classes.

### Mitigations

- Retrain quarterly on the latest manifest.
- Gate MALICIOUS verdicts behind the hybrid engine's rules layer.
- Enable drift monitoring on the TF-IDF vocabulary hash (see the Live
  Monitor page and `docs/RUNBOOK.md`).

### Ethical considerations

- The model is trained on data captured by a third party (CIC / CSE)
  under an academic license.
- Predictions should never be used as the sole basis for disciplinary
  or legal action against a person; they are a *signal* for human
  investigation.

### Caveats and recommendations

- **Always** inspect the narrative for any MALICIOUS verdict before
  acting.
- Combine with the autoencoder anomaly score for defence in depth.

---

## 2. CNN-LSTM sequence classifier (`deep/cnn_lstm`)

### Model details

- **Owner**: `pipelines/06_train_deep.py`.
- **Type**: Conv1D(64) → Conv1D(128) → BiLSTM(64) → attention pooling →
  Dense(128) → softmax. BatchNorm + Dropout(0.3) throughout, focal loss
  (γ = 2.0) with per-class weights.
- **Inputs**: Float32 windows of the feature vector (window = 32,
  zero-padded / truncated).
- **Outputs**: Softmax over canonical labels.
- **Persistence**: `artifacts/models/deep/cnn_lstm/<semver>/`.

### Intended use

High-precision triage of **unseen** attacks where the sequential
structure of the flow matters. Pairs naturally with the benign
autoencoder: the AE flags anomalies, the CNN-LSTM attributes them.

### Out of scope

- Not to be used to *explain* a prediction without SHAP / LIME — the
  softmax alone is not a justification.
- Not a replacement for the NLP model or the ANN when GPU acceleration
  is unavailable (see ADR-011).

### Factors

- **Sequence length is fixed at 32**: very long-lived flows are
  truncated. Slow-attack detection is best handled by the NLP model,
  not the deep model.
- **GPU-dependent**: mixed-precision training introduces small
  numerical drift; retrain on the same hardware class as production
  serving.

### Metrics

| Metric | Target | Where to find |
|--------|--------|---------------|
| Macro F1 | ≥ 0.85 | `model_card_cnn_lstm.json` → `metrics.macro_f1` |
| ROC-AUC (macro) | ≥ 0.95 | `model_card_cnn_lstm.json` → `metrics.roc_auc_macro` |
| Latency p95 | ≤ 50 ms / row | `model_card_cnn_lstm.json` → `latency.p95_ms` |

### Evaluation data

Same as the NLP model.

### Training data

Same as the NLP model.

### Known failure modes

1. **Adversarial benign-mimicking flows** defeat the AE; the supervised
   head still classifies them, but the anomaly layer will not flag
   them.
2. **Mixed-precision drift** on a different GPU class can degrade
   accuracy by a few points.
3. **The AE p99.5 threshold is calibrated on benign traffic** from the
   training manifest; new benign protocols may exceed it and produce
   false positives.

### Mitigations

- Run drift monitoring on the AE reconstruction error weekly.
- Combine AE flags with the rules layer before raising a MALICIOUS
  verdict.
- Retrain the AE on every quarterly manifest refresh.

### Ethical considerations

Same as the NLP model.

### Caveats and recommendations

- The AE is trained **only** on benign data. It is an outlier detector,
  not a classifier; its output must be fused with the supervised models.

---

## 3. Benign autoencoder (`deep/autoencoder`)

### Model details

- **Owner**: `pipelines/06_train_deep.py`.
- **Type**: 3-layer symmetric autoencoder, latent dim 8, MSE loss,
  trained on benign-only traffic.
- **Inputs**: Float32 feature vectors.
- **Outputs**: Reconstruction error per row. The anomaly threshold is
  the benign p99.5.
- **Persistence**: `artifacts/models/deep/autoencoder/<semver>/`.

### Intended use

Unsupervised anomaly detection: flag flows whose feature vector does
not look like the benign distribution seen during training.

### Out of scope

- Not a classifier. Do not use the AE output alone as a MALICIOUS
  verdict.
- Not a substitute for the supervised models when labelled data is
  available.

### Factors

- **Threshold is data-dependent**: p99.5 on the training benign set.
  Changing the benign set changes the threshold.
- **Feature scale matters**: always use the cleaner's fitted scaler.

### Metrics

| Metric | Target | Where to find |
|--------|--------|---------------|
| ROC-AUC | ≥ 0.85 | `model_card_autoencoder.json` → `metrics.roc_auc` |
| Best F1 | ≥ 0.70 | `model_card_autoencoder.json` → `metrics.best_f1` |
| TPR @ fitted threshold | ≥ 0.60 | `artifacts/reports/deep_evaluation_<version>.json` |
| FPR @ fitted threshold | ≤ 0.05 | same |

### Known failure modes

1. **Benign drift**: a new benign protocol raises the error
   distribution and produces false positives.
2. **Zero-day attacks that mimic benign traffic** will not be flagged.

### Mitigations

- Retrain the AE on the quarterly manifest.
- Monitor reconstruction error with PSI on the Live Monitor page.
- Combine AE flags with the rules layer before taking action.

---

## 4. ANN classifier (`ann/sklearn`, `ann/keras`)

### Model details

- **Owner**: `pipelines/07_train_ann.py`.
- **Types**:
  - `sklearn` — `MLPClassifier(hidden=[128, 64], alpha=1e-4)`.
  - `keras` — Dense(256) → Dense(128) → Dense(64) → softmax, BN +
    dropout(0.3).
- **Inputs**: Flat float32 feature vectors.
- **Outputs**: Softmax over canonical labels.
- **Persistence**: `artifacts/models/ann/<backend>/<semver>/`.

### Intended use

Fast tabular classifier. Used as the primary **batched predictor** when
GPU acceleration is unavailable.

### Out of scope

- Not a substitute for the deep model when long-range temporal
  structure matters.

### Metrics

Same targets as the CNN-LSTM, but with a slightly more lenient latency
target (p95 ≤ 10 ms / row).

### Known failure modes

1. **Scaler drift**: the ANN must be served with the same scaler as
   training (`artifacts/models/cleaner/cleaner.joblib`).
2. **Class-weighted training** inflates the recall of rare labels and
   can produce false positives on benign flows.
3. **Framework drift**: the sklearn / Keras versions must be pinned in
   `requirements.txt`.

### Mitigations

- Persist the fitted scaler with the model bundle.
- Pin the exact scikit-learn / Keras versions.
- Run the drift monitor weekly.

---

## 5. Hybrid engine (`hybrid/*`)

The hybrid engine is not a model per se; it is the **fusion layer** that
combines the four signals above. Its "model card" is the composite risk
scoring rule:

| Signal | Weight | Source |
|--------|--------|--------|
| Rule hit | 0.30 | `src/hybrid/rules.py` |
| Anomaly | 0.20 | `src/hybrid/anomaly.py` |
| Model confidence | 0.30 | NLP / ANN / deep |
| Family severity | 0.20 | `config/config.yaml:hybrid.family_severity` |

The fused score is scaled to 0–100 and thresholded:

- 0–30 → **BENIGN**
- 30–70 → **SUSPICIOUS**
- 70–100 → **MALICIOUS**

### Intended use

The only component the dashboard ever displays as a verdict. It is the
single decision surface across the three models.

### Known failure modes

1. **Weight mis-tuning** — if a signal is noisy, its weight can be
   reduced via `config/config.yaml:hybrid.risk_weights` without
   retraining.
2. **Threshold drift** — the 30 / 70 thresholds should be tuned per
   deployment.
3. **Rule staleness** — rules in `src/hybrid/rules.yaml` must be
   revisited when new attack families are added.

### Mitigations

- All thresholds and weights are configuration, not code.
- The dashboard shows the per-layer breakdown so an analyst can see
  which signal drove a verdict.
- The narrative engine cites the matched rules and MITRE techniques.