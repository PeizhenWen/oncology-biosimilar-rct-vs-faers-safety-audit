# Blinded Trial Safety Equivalence Versus Spontaneous Pharmacovigilance Reporting Divergence Across Five Oncology Biosimilar Families: A Multi-National Audit

Reproducible Python (3.10) and R (4.5.3) analysis pipelines, dual-engine statistical cross-verification routines (75 core parity checks), sensitivity audit scripts, publication figure generators, and frozen aggregate summary datasets comparing blinded oncology Phase III randomized controlled trial (RCT) safety equivalence against brand/suffix-attributed spontaneous pharmacovigilance reports across five oncology biologic families (trastuzumab, bevacizumab, rituximab, pegfilgrastim, and filgrastim; 2015–2026).

## Study Scope & Verified Cohorts
- **Blinded Oncology Phase III RCT Benchmark**: 21 blinded head-to-head Phase III trials (15 quadruple-, 5 double-, 1 triple-blind; *N* = 10,054 safety-evaluable patients) audited from ClinicalTrials.gov v2 (23 screened; NCT04268771 [rheumatoid arthritis] and NCT03511378 [open-label Phase IV] excluded), with Cochrane RoB-2 domain-level assessment, strict NA preservation for six trials lacking ClinicalTrials.gov mortality modules (*k* = 15 / 14 event-bearing primary mortality trials), and 21-trial published/participant-flow mortality recovery sensitivities.
- **US FDA FAERS (openFDA release October 28, 2026)**: Parallel unsampled 2015-Q1 to 2026-Q3 strict-subset `openfda.generic_name`-enriched INN traceability census (*N* = 464,992 records: 216,592 [46.6%] brand/four-letter-suffix attributed vs 248,400 [53.4%] bare-INN; US-only *N* = 184,798 vs non-US *N* = 280,194) and separate 10-stream `medicinalproduct` retrieval (236,974 raw ICSRs, +20,382 above the strict-subset count from non-generic-enriched brand entries, cross-pool overlaps, and pre-exclusion ADC/SC/statin/pegfilgrastim hits) curated via six-stage READUS-PV firewall to *N* = 73,331 exposure rows across 72,084 unique cases (15.8% relative to the 464,992-record INN census).
- **Health Canada Vigilance (through August 31, 2026)**: 46 complete quarters (2015-Q1 to 2026-Q2; *N* = 16,733 non-oncology-excluded family-exposure rows across 15,883 unique reports; 4,805 concurrent branded rows across 4,745 unique reports).
- **Transatlantic Regulatory Inventories**: 36 Drugs@FDA BLAs (5 originators, 31 biosimilars) and 58 EMA-authorized biosimilars across 2,778 EPAR records.

## Repository Contents

### `code/`
- `code/01_download_full_faers.py` — Unsampled openFDA FAERS brand/suffix ICSR retrieval and full-INN traceability count queries (2015-01-01 to 2026-09-30).
- `code/01a_download_regulatory_ctgov_canada.py` — EMA EPAR, Drugs@FDA, ClinicalTrials.gov v2, and Health Canada Vigilance extraction pipeline.
- `code/01b_fetch_curated_pivotal_rcts.py` — Audited arm-level extraction of head-to-head oncology biosimilar RCTs from ClinicalTrials.gov v2.
- `code/02_analyze_biosimilars.py` — Master Python (3.10) pipeline: REML+KNHA TOST equivalence, six-stage FAERS curation, harmonized MedDRA endpoints, active-comparator multivariable logistic regressions, Reporter-Channel Divergence Index (RCDI), Health Canada descriptive trends & staggered WLS-HAC ITS, strict-subset US-versus-non-US tipping-point matrices, Schuemie empirical null calibration (LOO-CV), covariate-adjusted 24-specification multiverse, and invocation of R cross-verification.
- `code/02b_r_crosscheck.R` — Independent R (4.5.3; `metafor` 5.2.1 + `sandwich`) dual-engine verification across 75 core computational checks (4 REML+KNHA, 25 core FAERS GLMs across all 5 families × 5 endpoints, 6 pooled RCDI interactions, 16 Health Canada WLS-HAC ITS, 23 DerSimonian–Laird pools, and 1 empirical null).
- `code/03_sensitivity_audits.py` — Comprehensive sensitivity suite: 21-trial augmented mortality & tipping-point models, follow-up-window meta-regression, RCT infusion/hypersensitivity pooling, Cochrane RoB-2 summary, stabilized inverse-probability-of-attribution weighting (IPAW) with Horvitz–Thompson cluster-robust SEs, 4-category reporter model, dual HCP+serious restriction, family-fixed-effects & concurrent-originator-controlled post-launch maturity regression, 24-PT negative-control sensitivity & calibrated primary aRORs, 2017-Q4 inclusion, and Health Canada unit reconciliation & Hard Composite decomposition.
- `code/04_make_figures.py` — Publication-grade vector PDF generator (`Figure_1.pdf`–`Figure_3.pdf` and `Figure_S1.pdf`–`Figure_S3.pdf`; TrueType fonttype 42, zero Type 3 fonts).

### `results/`
- `results/master_results.json` — Frozen primary analysis summary metrics.
- `results/sensitivity_audits_results.json` — Frozen sensitivity analysis ledger (RCT, FAERS IPAW/4-category/maturity/24-PT, Health Canada).
- `results/r_crosscheck_results.json` — Frozen 75-check Python-versus-R parity verification ledger (`max |Δ| ≤ 2.79 × 10⁻⁵`).
- `results/rct_timeframes_ctgov.json` — Verbatim ClinicalTrials.gov observation windows across all 21 blinded Phase III RCTs.
- `results/rct_rob2_and_irr_audit.json` — Cochrane RoB-2 domain audit and CT.gov infusion/hypersensitivity counts.
- `results/faers_inn_traceability_census.json` — Strict-subset 464,992-record US-versus-non-US INN traceability census.

### `environment/`
- `environment/python_environment.txt` — Python 3.10 package manifest.
- `environment/r_session_info.txt` — R 4.5.3 session and package versions (`metafor`, `sandwich`, `lmtest`, `jsonlite`).
- `environment/manifest_sha256.json` — SHA-256 integrity manifest covering all scripts and frozen result JSON files.

## Reproduction

1. Install the Python (3.10) and R (4.5.3) dependencies documented in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Run `code/01*.py` to retrieve raw open-access datasets from openFDA, ClinicalTrials.gov, Drugs@FDA, EMA EPAR, and Health Canada Vigilance (set `CANADA_VIGILANCE_DIR` to the extracted Health Canada CSV directory).
3. Execute `code/02_analyze_biosimilars.py` (which invokes `code/02b_r_crosscheck.R`) and `code/03_sensitivity_audits.py` to regenerate all primary, sensitivity, and 75-check dual-engine verification outputs.
4. Execute `code/04_make_figures.py` to reproduce all main and supplementary vector figures directly from `results/master_results.json`.
5. Verify script and summary-output integrity against `environment/manifest_sha256.json`.
