# Blinded Trial Safety Equivalence Versus Spontaneous Pharmacovigilance Reporting Divergence Across Five Oncology Biosimilar Families: A Multi-National Audit

Reproducible Python and R analysis scripts, TOST equivalence and REML-KNHA meta-analysis cross-verification routines, figure-generation code, and frozen aggregate summary tables comparing blinded randomized controlled trial safety equivalence against spontaneous pharmacovigilance reporting across five oncology biosimilar families using ClinicalTrials.gov, openFDA FAERS, EMA EPAR, and Health Canada Vigilance open data.

## Contents

### `code/`
- `code/01_download_full_faers.py`
- `code/01a_download_regulatory_ctgov_canada.py`
- `code/01b_fetch_curated_pivotal_rcts.py`
- `code/02_analyze_biosimilars.py`
- `code/02b_r_crosscheck.R`
- `code/04_make_figures.py`

### `results/`
- `results/master_results.json`
- `results/r_crosscheck_results.json`

### `environment/`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`
- `environment/manifest_sha256.json`

## Reproduction

1. Install the Python (3.10) and R (4.5.3) package dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Run the data acquisition script(s) (`code/01*.py`) to retrieve the open-access public datasets from their authoritative upstream portals.
3. Execute the primary analytical script(s) (`code/02*.py`) and independent R cross-verification script(s) (`code/02*.R`) to regenerate the aggregate summary outputs in `results/`.
4. Execute the publication figure script(s) (`code/04*.py`) to reproduce the vector figures.
5. Verify file integrity of all scripts and frozen summary outputs against `environment/manifest_sha256.json`.
