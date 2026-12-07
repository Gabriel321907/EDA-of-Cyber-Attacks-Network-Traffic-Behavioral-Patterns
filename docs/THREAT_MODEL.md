<!-- FILE: docs/THREAT_MODEL.md -->
# Threat Model

This document enumerates the threats that CybersecurityEDA is designed to
address, and the threats that the *project itself* must be defended
against. Both perspectives matter: the first is the "detection" side of
the capstone, the second is the "operational security" side of the code,
data and models.

The structure follows a lightweight STRIDE variant:

1. **Assets** — what we are trying to protect.
2. **Adversaries** — who might attack.
3. **Detection scope** — the threats the ML pipeline is designed to catch.
4. **Adversarial risks to the pipeline** — the ways an attacker can defeat
   the ML detection.
5. **Software supply-chain risks** — how the project itself can be
   compromised.
6. **Out-of-scope threats** — what this project does *not* attempt to
   solve.
7. **Residual risks** — what remains after all mitigations.

This is a research prototype; the threat model is deliberately candid
about its own limits.

---

## 1. Assets

| Asset | Sensitivity | Owner |
|-------|-------------|-------|
| Raw flow CSVs in `data/raw/` | Public (CIC) | CIC / CSE |
| Sample Parquets in `data/samples/` | Internal | This project |
| Cleaned train/val Parquets in `data/processed/` | Internal | This project |
| Trained model artifacts in `artifacts/models/` | Internal | This project |
| Predictions and narratives in `artifacts/reports/` | Internal | This project |
| API predictions (runtime) | Internal | This project |
| Registry metadata (git commit, manifest sha) | Internal | This project |

The dataset itself is a public research dataset. The project's model
artifacts and predictions could reveal attack-detection tradecraft if
leaked; they are treated as internal.

---

## 2. Adversaries

| Adversary | Capability | Motivation |
|-----------|------------|------------|
| **Automated scanner** | Blind scanning, no knowledge of the ML | Recon, credential stuffing |
| **Botnet operator** | Distributed volumetric traffic | Disruption, extortion |
| **Targeted attacker** | Knowledge of the deployed model class | Evasion, exfiltration |
| **Insider** | Read access to training pipeline | Data exfiltration |
| **Dependency attacker** | Ability to publish a malicious package | Supply chain |

The first three are the adversaries the ML pipeline is *designed to
detect*. The last two are the adversaries the *project* must be
defended against.

---

## 3. Detection scope

The hybrid engine is designed to detect:

| Family | Technique (representative) | Detection layer |
|--------|---------------------------|-----------------|
| `brute_force` | T1110.001 (FTP / SSH password guessing) | Rules + NLP |
| `dos` | T1498.001 / T1499.001 (GoldenEye / Slowloris / Hulk / SlowHTTPTest) | Rules + NLP + Deep |
| `ddos` | T1498.002 (LOIC / HOIC) | Rules + NLP + Deep |
| `web` | T1190 / T1059.007 (SQLi, XSS, web brute-force) | Rules + NLP |
| `infiltration` | T1190 / T1046 / T1041 (lateral movement, exfiltration) | Rules + AE anomaly |
| `botnet` | T1071.001 (C2 beaconing) | Rules + NLP |
| `heartbleed` | T1190 (TLS heartbeat leak) | Rules + NLP |

Detection scope is bounded by the training data: **only the attack
families represented in the ten CIC-IDS2018 files can be reliably
recognised**. Unseen attacks fall back to the autoencoder anomaly layer
and (if confident) the nearest known family.

---

## 4. Adversarial risks to the pipeline

These are the ways an attacker can *defeat* the ML detection.

### 4.1 Evasion by mimicry

An attacker can craft flows that mimic the benign distribution closely
enough to defeat the AE (its reconstruction error stays below p99.5).
The supervised models still classify them, but the anomaly layer will
not flag them.

**Mitigations:**
- The hybrid engine fuses the anomaly layer with the rule and model
  layers, so a mimicked anomaly is caught only if the supervised
  classifier is confident.
- Per-family confidence thresholds (see `docs/MODEL_CARDS.md`) reduce
  false negatives on rare families.

**Residual risk:** unknown, but non-zero. This is the standard
limitation of any supervised model.

### 4.2 Poisoning through manifest contamination

An attacker with write access to `data/raw/` can inject rows that shift
the training distribution. If a contaminated manifest is published and
the pipelines are re-run, the resulting models will learn from the
poisoned data.

**Mitigations:**
- The ingest pipeline records the SHA-256 of every raw file in
  `data/samples/manifest.json`. Any change to a raw file is visible in
  the manifest diff.
- The registry stores the manifest SHA in every model sidecar. A model
  whose manifest SHA does not match the current manifest cannot be
  promoted automatically.
- `docs/RUNBOOK.md` documents the procedure to invalidate a registry
  version when contamination is suspected.

### 4.3 Label flipping through dirty raw labels

The CIC raw label column is dirty. A naive pipeline that accepts the
raw string would produce mislabelled training data.

**Mitigations:**
- `config/labels.yaml` is the *only* source of truth for canonical
  labels. Any raw label not present in the YAML is rejected and logged
  to `artifacts/ingest_rejects.parquet`.
- `tests/test_schema.py` verifies that every alias in the YAML
  round-trips to the expected canonical label.

### 4.4 Model extraction via the API

An adversary with API access can query the model repeatedly and
reconstruct a surrogate model.

**Mitigations:**
- The API rate limit (`config/config.yaml:api.rate_limit_per_min`) caps
  the query rate per IP.
- The API is bound to `127.0.0.1` in the compose file, so the surface is
  not exposed publicly by default.
- Predictions are accompanied by narratives, which are more expensive to
  extract than raw probabilities and add noise to any surrogate model.

**Residual risk:** a determined attacker with local access can still
extract the model. This is inherent to any black-box ML service.

### 4.5 Adversarial inputs to the API

A malicious client can send crafted feature values designed to trigger
specific outputs, or oversized batches designed to exhaust memory.

**Mitigations:**
- Pydantic v2 schemas reject unknown fields, validate every numeric
  value, and cap the batch size at the number of rows the API is willing
  to score in one call.
- The API logs every request with a request id (`api/middleware.py`).

### 4.6 Prompt/template injection in the narrative engine

The narrative engine is a template-based slot filler, not an LLM. It has
no way to be "prompt-injected". Adversarial inputs cannot escape the
fixed template — they can only fill its slots.

---

## 5. Software supply-chain risks

These are the ways the *project* can be compromised.

### 5.1 Dependency vulnerabilities

The project pins every dependency in `requirements.txt`. A pinned
version can still contain a vulnerability published after the pin was
made.

**Mitigations:**
- The `RUNBOOK.md` documents a quarterly review of `pip install
  --upgrade --dry-run` output to identify pinned versions with new
  CVEs.
- The `environment.yml` mirrors the same pins so the development
  environment matches production.

### 5.2 Malicious package injection

An attacker with write access to a registry can publish a new version
of a dependency that shadows a legitimate one.

**Mitigations:**
- All dependencies are pinned to exact versions, not ranges.
- `requirements.txt` includes hashes (see the pinned `--hash` lines) so
  pip refuses to install a modified package.

### 5.3 Container escape via the dashboard

The dashboard container mounts `data/` and `artifacts/` read-only. It
also mounts `config/` read-only. The Streamlit process runs as a
non-root user (`ceda`) with a minimal base image.

**Mitigations:**
- `docker/Dockerfile.dashboard` uses a non-root user and `tini` as
  PID 1.
- The compose file binds the dashboard to `127.0.0.1` only.

### 5.4 Model supply-chain attack via the registry

An attacker with write access to `artifacts/models/` can replace a
model's weights with malicious ones. The registry is not
cryptographically signed.

**Mitigations:**
- The registry stores the git commit, the manifest SHA, and the
  artifact filenames in `metadata.json`. A model whose manifest SHA does
  not match the current manifest is rejected by the promotion gate.
- The `RUNBOOK.md` documents how to audit a model's published metadata
  before promoting it.

**Residual risk:** without signing, a determined attacker with write
access to `artifacts/models/` can still inject a malicious artifact.
This is out of scope for a research prototype but is documented for a
production fork.

---

## 6. Out-of-scope threats

The following threats are **not** addressed by this project:

- **Encrypted traffic analysis.** The pipeline operates on
  CICFlowMeter's flow statistics, not raw packets. It cannot see inside
  TLS or SSH.
- **Insider threat detection.** The dataset does not contain labels for
  insider behaviour.
- **Host-level threats.** The pipeline is a network-flow classifier; it
  does not see process execution, file access, or privilege escalation.
- **Physical threats.** Data-centre access, hardware tampering, etc.
- **Zero-day signature generation.** The pipeline can flag anomalous
  flows, but it does not *name* a new family; the narrative cites the
  nearest known family.

---

## 7. Residual risks

After all mitigations, the following residual risks remain:

| Risk | Likelihood | Impact | Notes |
|------|-----------|--------|-------|
| Unseen attack family misclassified | High | Medium | Mitigated by the anomaly layer; documented in MODEL_CARDS.md |
| Adversarial flow that mimics benign traffic | Medium | High | Inherent to any supervised ML |
| Model extraction via the API | Low | Medium | Rate limit + localhost binding |
| Poisoned raw data | Medium | High | SHA-256 manifest + registry gate |
| Compromised dependency | Low | High | Pinned versions + quarterly review |
| Compromised model artifact | Low | High | Registry metadata + manual audit |

The residual-risk table is the summary the capstone evaluator should
read first.

---

## 8. References

- MITRE ATT&CK — https://attack.mitre.org/
- CIC-IDS2018 dataset — https://www.unb.ca/cic/datasets/ids-2018.html
- NIST AI Risk Management Framework — https://www.nist.gov/itl/ai-risk-management-framework
- OWASP Top 10 — https://owasp.org/www-project-top-ten/
- Mitchell et al., *Model Cards for Model Reporting*, 2019.