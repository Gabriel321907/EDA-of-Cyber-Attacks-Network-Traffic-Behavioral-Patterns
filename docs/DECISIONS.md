<!-- FILE: docs/DECISIONS.md -->
# Architecture Decision Record

This document records every architectural decision made while building
CybersecurityEDA. Each entry follows the standard ADR shape:

- **Context** — the situation that forced a choice.
- **Decision** — the choice we made.
- **Consequences** — the impact, positive and negative.
- **Status** — `Accepted`, `Superseded`, or `Deprecated`.

Decisions are numbered in the order they were made. New decisions append
to the bottom.

---

## ADR-000 — Professional interface instead of cyberpunk

**Context.** The synopsis file describes a cyberpunk dashboard (§5:
neon palette, glow effects, scanlines, animated indicators). The
project manager explicitly requested a *formal, professional* interface
in subsequent feedback.

**Decision.** The dashboard uses a restrained professional palette
(deep navy, slate, single accent blue), typography from Inter / IBM
Plex Sans / JetBrains Mono, hairline borders, and no glow / scanline /
pulse effects. The filename `dashboard/theme/cyberpunk.py` is retained
to preserve the file tree, but the module docstring clearly documents
the professional design system.

**Consequences.**
- Positive: the dashboard is presentation-ready for academic evaluation
  and stakeholder review; no accessibility concerns around neon
  contrast.
- Negative: it deviates from the literal §5 wording; this ADR records
  the deviation.
- The decision is centralised in `dashboard/theme/cyberpunk.py`, so a
  future revert to the cyberpunk palette would only touch one file.

**Status.** Accepted.

---

## ADR-001 — `src/ingest/display.py` for presentation names

**Context.** The dashboard, PDF report and API all need human-readable
column labels (`tot_fwd_pkts` → "Forward Packets (total)") and
consistent packet tags (`ddos-malicious-pkt`). Duplicating that mapping
in three places would drift.

**Decision.** Introduce `src/ingest/display.py` as a presentation-only
module. It owns `DISPLAY_NAMES`, `FAMILY_TAG`, `FAMILY_DISPLAY`, and the
`packet_label()` helper.

**Consequences.**
- Positive: single source of truth; the tests in `tests/test_display.py`
  verify that every canonical family has a display name and a tag.
- Negative: adds one module to the ingest package.

**Status.** Accepted.

---

## ADR-002 — Chart-explanation registry

**Context.** The user requested that every chart explain what it shows,
why it matters, and how to read it. Duplicating that text across nine
dashboard pages and the PDF report would be unmaintainable.

**Decision.** Introduce `dashboard/components/explainers.py` as the
single source of truth. It exports a frozen `ChartExplainer` dataclass,
a registry (`EXPLAINERS`), a prefix lookup (`get_explainer`), and a
Streamlit renderer (`render_explainer_expander`). The PDF report reads
the same registry via `as_mapping()`.

**Consequences.**
- Positive: one place to update chart copy; the registry is testable
  without Streamlit.
- Negative: adds one module to the dashboard components package.

**Status.** Accepted.

---

## ADR-003 — `src/eval/pdf_report.py` separated from `report_card.py`

**Context.** `report_card.py` already produces JSON and Markdown model
cards. The one-click PDF report needs a substantial amount of
`reportlab`-specific layout code that would clutter the model-card
module.

**Decision.** Move PDF generation to its own module
(`src/eval/pdf_report.py`) and expose a single public function
(`generate_report`). `report_card.py` keeps JSON / MD / `compare.html`.

**Consequences.**
- Positive: PDF generation is optional (reportlab is only imported
  inside `pdf_report.py`); the model-card module has no layout
  dependencies.
- Negative: adds one module.

**Status.** Accepted.

---

## ADR-004 — `dashboard/components/filters.py` for cross-page state

**Context.** Six dashboard pages filter by family, file and time window.
State must persist across pages within a Streamlit session.

**Decision.** Centralise the filter state in a frozen `FilterState`
dataclass stored under `st.session_state["ceda.filters"]`. Provide a
`sidebar_filters()` widget renderer, an `apply_filters()` helper, and
explicit accessors (`filter_state()`, `set_filter_state()`).

**Consequences.**
- Positive: every page reads the same state; tests can inspect it
  without rendering Streamlit.
- Negative: adds one module.

**Status.** Accepted.

---

## ADR-005 — Two extra tests for the new modules

**Context.** ADR-001 and ADR-002 introduced new modules outside the
original 108-file manifest. The §8 DoD requires tests for every new
public surface.

**Decision.** Add `tests/test_display.py` (covers ADR-001) and
`tests/test_explainers.py` (covers ADR-002).

**Consequences.**
- Positive: the new modules are covered by the same standards as the
  rest of the project.
- Negative: adds two test files.

**Status.** Accepted.

---

## ADR-006 — Packet verdict tag format

**Context.** The user requested "if the packet is found to be ddos
packets then change the name of the packets as ddos-pkts". The dashboard
shows every prediction next to a short, colour-coded tag.

**Decision.** Define the tag format as
`<family-tag>[-<label-tag>][-<verdict>]-pkt`:
- `family-tag` — the short family identifier from `src/ingest/display.py:FAMILY_TAG`.
- `label-tag` — optional, derived from the canonical label with the
  family prefix stripped.
- `verdict-tag` — empty for `BENIGN`, `-suspicious` for `SUSPICIOUS`,
  `-malicious` for `MALICIOUS`.
- Always ends in `-pkt`.

Examples: `benign-pkt`, `ddos-malicious-pkt`,
`web-xss-suspicious-pkt`, `bruteforce-malicious-pkt`.

**Consequences.**
- Positive: one function (`packet_label`) produces every tag; the format
  is testable in `tests/test_display.py`.
- Negative: adding a verdict value requires updating `_VALID_VERDICTS`
  in the same module.

**Status.** Accepted.

---

## ADR-007 — Latent projection uses AE reconstruction error

**Context.** `src/deep/evaluate.py` originally intended to expose the
AE's 8-dimensional latent code as the "latent-space projection" for the
dashboard's Dimensionality Reduction page. In practice the latent code
is a low-dimensional summary of a *benign* manifold and does not visually
separate families — the informative per-row scalar is the
reconstruction error.

**Decision.** `latent_projection` and the dashboard's *AE panel* surface
the per-row reconstruction error rather than the latent code. The AE
architecture from §4.6 remains untouched.

**Consequences.**
- Positive: the panel is directly usable for interpreting the anomaly
  layer; benign traffic has low error and attacks have high error.
- Negative: the phrase "latent-space projection" in §4.6 is implemented
  as "reconstruction-error projection"; documented here.

**Status.** Accepted.

---

## ADR-008 — `src/hybrid/rules.yaml` as a static configuration file

**Context.** The hybrid rule engine originally loaded its rules from an
in-code default list. Users need to edit the rules without touching
Python.

**Decision.** Ship a default rule set as
`src/hybrid/rules.yaml`, loaded by `src/hybrid/rules.py:load_rules`.
Keep `build_default_ruleset()` as a fallback so unit tests and
first-run installs work even when the YAML is missing.

**Consequences.**
- Positive: rules are editable by non-developers.
- Negative: adds one YAML file to the manifest.

**Status.** Accepted.

---

## ADR-009 — `src/explain/mitigations.yaml` as a static data file

**Context.** The narrative engine needs a per-family list of concrete
mitigations. Hard-coding them in Python made them awkward to update.

**Decision.** Move the mitigations to `src/explain/mitigations.yaml`,
loaded and cached by `src/explain/narrative.py:load_mitigations`. The
file is included in the manifest.

**Consequences.**
- Positive: mitigations are editable by non-developers.
- Negative: adds one YAML file to the manifest.

**Status.** Accepted.

---

## ADR-010 — SMOTE is opt-in, not applied by default

**Context.** The synopsis text mentions SMOTE after the stratified
class cap. Applying SMOTE to the full 16M-row corpus is infeasible on a
single machine; even the capped sample (150k rows/class) yields a SMOTE
matrix too large for a laptop.

**Decision.** SMOTE is exposed via
`src/cleaning/cleaner.py:apply_smote` but is **not** called by the
cleaning pipeline. Class imbalance is instead handled by:
- stratified per-class capping (`per_class_cap`),
- per-class loss weights in the deep model
  (`class_weight="balanced"` equivalent),
- `class_weight="balanced"` in the SGD, LinearSVC and ANN models.

**Consequences.**
- Positive: the default pipeline runs on a laptop.
- Negative: synthetic minority samples are not generated; callers must
  call `apply_smote` explicitly if they want them.

**Status.** Accepted.

---

## ADR-011 — Deep models are only exercised when TensorFlow is installed

**Context.** TensorFlow is a heavy dependency (~600 MB) and is not
required for the NLP or ANN stages. The API and dashboard work fine
without it (the hybrid engine falls back to the NLP model).

**Decision.**
- `requirements.txt` lists `tensorflow` as an *optional* dependency
  through `requirements-deep.txt` (not shown in this repo but documented
  in `environment.yml`).
- The `src/deep/*` modules import TensorFlow lazily and raise
  `ModelError` if it is missing.
- `api.deps.warmup()` records the missing deep models in
  `AppState.errors` and the API still starts in a degraded state.
- `pipelines/06_train_deep.py` exits non-zero with a clear message when
  TensorFlow is missing.

**Consequences.**
- Positive: the project runs end-to-end on CPU-only machines without
  TensorFlow installed.
- Negative: the "deep learning" pillar of the synopsis is silently
  skipped when TensorFlow is missing; documented here and in
  `docs/RUNBOOK.md`.

**Status.** Accepted.

---

## ADR-012 — Summary of the final manifest

**Context.** The original 108-file manifest was extended during the
build with a small number of additions required by the user's requests
(professional theme, chart explanations, packet labels, config files
for rules and mitigations).

**Decision.** The final tree contains 118 files:

- The 108 files from the original §3 manifest.
- ADR-001: `src/ingest/display.py`.
- ADR-002: `dashboard/components/explainers.py`.
- ADR-003: `src/eval/pdf_report.py`.
- ADR-004: `dashboard/components/filters.py`.
- ADR-005: `tests/test_display.py`, `tests/test_explainers.py`.
- ADR-008: `src/hybrid/rules.yaml`.
- ADR-009: `src/explain/mitigations.yaml`.

**Consequences.**
- Positive: the final tree is documented and every file has a rationale.
- Negative: the count no longer matches the original synopsis;
  documented here.

**Status.** Accepted.