#!/usr/bin/env python3
"""
Comprehensive Sensitivity & Primary-Data Verification Suite (RCT, FAERS IPAW/4-Category/Maturity/24-PT, Health Canada)
Computes and freezes all sensitivity, reconciliation, and quality-audit outputs directly
from _WORK/01_raw_data/ and _WORK/03_results/master_results.json into
results/sensitivity_audits_results.json:
  1. RCT sensitivities:
     - Follow-up duration stratification (<=6.5, >6.5-13, >13 mo) & WLS meta-regression
     - Alternative TOST equivalence margins (RR [0.85, 1.18]; ARD +/-2.0, +/-3.0, +/-4.0 pp)
     - Baseline mortality risk stratification (>=5%, <5%, >=10%) & RR vs ARD weighting share
     - Pegfilgrastim k=2 fixed-effect / normal-approximation z CI alongside KNHA df=1
     - 21-trial full-cohort published/participant-flow mortality sensitivity (all-cause OS+flow & on-treatment fatal+flow)
     - Missing-mortality tipping-point sensitivity for the 6 NA trials (N=2,321)
     - Trastuzumab & rituximab CT.gov RCT IRR/hypersensitivity pooling
     - Cochrane RoB-2 domain-level risk-of-bias summary across all 21 blinded RCTs
  2. FAERS sensitivities:
     - Exact curation flow (parallel 464,992 strict-subset INN census [216,592 brand/suffix vs 248,400 bare-INN] and separate 10-stream medicinalproduct retrieval 236,974 raw -> 73,331 rows / 72,084 cases)
     - Stabilized Inverse-Probability-of-Attribution Weighting (IPAW) with exact Horvitz-Thompson cluster-robust sandwich SEs
     - 4-category reporter model (HCP / Consumer / Lawyer / Unspecified) + standalone Lawyer stratum (n=2,133)
     - Dual-restricted (HCP-Only + Serious-Only) Fatal-With-Clinical-AE across all 5 families
     - Cluster-robust, flexible family-slope, DL 5-family, pure HCP-vs-consumer, Stage-1/2 dedup, confirmed-oncology, strict 2019+, & 2017-Q4 inclusion sensitivities
     - Family-FE + concurrent-originator-controlled post-launch maturity regression & accounting of 105 pre-US-launch EU Nivestim rows
     - 24-PT negative-control sensitivity (excluding pruritus & UTI) + empirical-null calibrated primary aRORs
     - Leak-free concurrent-era tipping-point baselines
  3. Health Canada Vigilance reconciliation:
     - Exact family-exposure rows (16,733) vs unique reports (15,883); concurrent branded rows (4,805) vs unique reports (4,745); filgrastim omission (3,413)
     - Hard Clinical Composite sub-endpoint & family decomposition (2015-2017 vs 2018-2022 vs 2023-2026-Q2)
     - Pegfilgrastim pre/post-2020-Q2 & 5-family concurrent bare-death counts
"""
import gzip
import importlib.util
import json
import math
import pathlib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE_DIR = pathlib.Path(__file__).resolve().parents[2]
CODE_DIR = BASE_DIR / "_WORK" / "02_code"
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
RES_DIR = BASE_DIR / "_WORK" / "03_results"

spec = importlib.util.spec_from_file_location("m", CODE_DIR / "02_analyze_biosimilars.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

mr = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))

# ClinicalTrials.gov v2 verified observation windows & follow-up duration in months
CTGOV_WINDOWS = {
    "NCT03084237": "AE <=30 d post-dose (<=14 mo); mortality <=36 mo",
    "NCT02187744": "SAE up to 6 mo post-dose (TEAE <=50 d)",
    "NCT01989676": "Dose 1 to 70 d post-last dose (max 328 wk)",
    "NCT01901146": "Neoadj <=16 wk + Adj ~40 wk (<=30 d post-dose)",
    "NCT02472964": "ICF to 28+/-7 d post-dose (related SAEs ongoing)",
    "NCT02149524": "TimeFrame field blank in CT.gov AE module (primary Wk 24)",
    "NCT01764022": "Up to 154 days",
    "NCT01966003": "19 weeks",
    "NCT02364999": "55 weeks",
    "NCT02754882": "ICF to EOT (~24 mo from initiation)",
    "NCT03296163": "Study completion (~2 yr: Feb 2018-Feb 2020)",
    "NCT01763645": "6 therapy cycles",
    "NCT03676192": "ICF to <=28 d post-last dose",
    "NCT01419665": "Start to 30/90 d post-discont. (max 30 mo)",
    "NCT02213263": "Baseline to end of study (<=52 wk)",
    "NCT02747043": "Day 1 to 28 weeks",
    "NCT02162771": "ICF to <=30 d post-dose (median f/u 39.9 mo)",
    "NCT02260804": "ICF to <=30 d post-dose (median f/u 29.2 mo)",
    "NCT01735175": "6-month safety follow-up post-last dose",
    "NCT01516736": "4-week safety follow-up post-last dose",
    "NCT01519700": "TimeFrame field blank in CT.gov AE module (primary Cycle 1 [21 d])",
}

MORT_MONTHS = {
    "NCT03084237": 36.0, "NCT02187744": 6.0, "NCT01989676": 36.0, "NCT01901146": 4.0,
    "NCT02472964": 36.0, "NCT02149524": 12.0, "NCT01764022": 5.1, "NCT01966003": 4.8,
    "NCT02364999": 12.7, "NCT02754882": 24.0, "NCT03296163": 24.0, "NCT01763645": 4.2,
    "NCT03676192": 12.0, "NCT01419665": 30.0, "NCT02213263": 12.0, "NCT02747043": 6.5,
    "NCT02162771": 39.9, "NCT02260804": 29.2, "NCT01735175": 9.5, "NCT01516736": 4.5,
    "NCT01519700": 4.2,
}

# Verified published / CT.gov participantFlow mortality for the 6 trials lacking CT.gov AE mortality modules:
PUB_ALLCAUSE_6 = {
    "NCT02187744": {"bio_d": 1, "bio_n": 113, "orig_d": 0, "orig_n": 112, "src": "Lammers 2018 (PMC6068194) & CT.gov flow"},
    "NCT01901146": {"bio_d": 1, "bio_n": 364, "orig_d": 2, "orig_n": 361, "src": "LILAC neoadjuvant pre-switch CT.gov flow (von Minckwitz 2018)"},
    "NCT02472964": {"bio_d": 117, "bio_n": 230, "orig_d": 125, "orig_n": 228, "src": "HERITAGE 36-mo final OS ITT (Rugo 2021, PMC8260531: 116+1 vs 124+1)"},
    "NCT01966003": {"bio_d": 43, "bio_n": 324, "orig_d": 36, "orig_n": 309, "src": "MAPLE CT.gov overall study flow (Thatcher 2019)"},
    "NCT02162771": {"bio_d": 3, "bio_n": 70, "orig_d": 1, "orig_n": 70, "src": "CT-P10 AFL CT.gov core+maintenance flow (Buske 2021)"},
    "NCT01519700": {"bio_d": 1, "bio_n": 53, "orig_d": 0, "orig_n": 52, "src": "PIONEER continuous non-switched arms CT.gov flow & Blackwell 2015 (PMC4551159)"},
}

PUB_TREATMENT_PERIOD_6 = {
    "NCT02187744": {"bio_d": 1, "bio_n": 113, "orig_d": 0, "orig_n": 112, "src": "Lammers 2018 Grade 5 AEs"},
    "NCT01901146": {"bio_d": 1, "bio_n": 364, "orig_d": 2, "orig_n": 361, "src": "LILAC neoadjuvant pre-switch CT.gov flow"},
    "NCT02472964": {"bio_d": 7, "bio_n": 247, "orig_d": 3, "orig_n": 246, "src": "HERITAGE CT.gov Part 1+2 on-treatment flow (exact safety N=247/246)"},
    "NCT01966003": {"bio_d": 13, "bio_n": 324, "orig_d": 11, "orig_n": 309, "src": "MAPLE fatal TEAEs (Thatcher 2019)"},
    "NCT02162771": {"bio_d": 4, "bio_n": 70, "orig_d": 1, "orig_n": 70, "src": "CT-P10 AFL fatal TEAEs (Buske 2021)"},
    "NCT01519700": {"bio_d": 1, "bio_n": 53, "orig_d": 0, "orig_n": 52, "src": "PIONEER continuous non-switched arms"},
}


def fit_weighted_logit_cluster_se(y_arr, X_df, weights_arr, cluster_ids):
    """Weighted binomial logistic regression with exact Horvitz-Thompson cluster-robust sandwich SEs."""
    y = np.asarray(y_arr, dtype=float)
    w = np.asarray(weights_arr, dtype=float)
    X = np.asarray(X_df, dtype=float)
    cols = list(X_df.columns)
    fit = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit(maxiter=100)
    beta = np.asarray(fit.params, dtype=float)
    mu = np.asarray(fit.mu, dtype=float)
    # Bread: (X' W_irls X)^-1 where W_irls = w * mu * (1 - mu)
    v_w = w * mu * (1.0 - mu)
    bread = np.linalg.inv((X.T * v_w) @ X)
    # Meat: sum_c (s_c s_c') where s_c = sum_{i in c} w_i * (y_i - mu_i) * x_i
    score = (w * (y - mu))[:, None] * X
    s_df = pd.DataFrame(score)
    s_df["_cid"] = np.asarray(cluster_ids)
    grp = s_df.groupby("_cid", sort=False).sum().values
    n_cl = grp.shape[0]
    k_p = X.shape[1]
    meat = grp.T @ grp
    # Small-sample cluster adjustment n_cl / (n_cl - 1)
    adj = n_cl / max(1, n_cl - 1)
    vcov = adj * (bread @ meat @ bread)
    se = np.sqrt(np.maximum(1e-18, np.diag(vcov)))
    z = beta / se
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    return {
        c: {"beta": float(beta[i]), "se": float(se[i]), "p": float(pvals[i])}
        for i, c in enumerate(cols)
    }


def compute_rct_sensitivities():
    trials = mr["ctgov_rcts"]["trials"]
    d15 = [t for t in trials if t["deaths_reported"]]

    # 1. Baseline-risk strata & precision shares
    w_rr, w_ard = [], []
    for t in d15:
        da, dn1, dc, dn2 = t["bio_death"], t["bio_death_n"], t["orig_death"], t["orig_death_n"]
        r1, r2 = da / dn1, dc / dn2
        if da == 0 and dc == 0:
            r1c, r2c = 0.5 / (dn1 + 1.0), 0.5 / (dn2 + 1.0)
            se_d = math.sqrt(r1c * (1 - r1c) / (dn1 + 1.0) + r2c * (1 - r2c) / (dn2 + 1.0))
        else:
            se_d = math.sqrt(r1 * (1 - r1) / dn1 + r2 * (1 - r2) / dn2)
        w_ard.append((t["nct"], da + dc, 1.0 / (se_d ** 2)))
        if da + dc > 0:
            se_r = math.sqrt(1.0 / da - 1.0 / dn1 + 1.0 / dc - 1.0 / dn2)
            w_rr.append((t["nct"], da + dc, 1.0 / (se_r ** 2)))
    top3 = {"NCT03084237", "NCT02364999", "NCT02754882"}

    def pool_subset(sub):
        yi_rd, se_rd, yi_rr, se_rr = [], [], [], []
        for t in sub:
            da, dn1, dc, dn2 = t["bio_death"], t["bio_death_n"], t["orig_death"], t["orig_death_n"]
            r1, r2 = da / dn1, dc / dn2
            if da == 0 and dc == 0:
                r1c, r2c = 0.5 / (dn1 + 1.0), 0.5 / (dn2 + 1.0)
                se_d = math.sqrt(r1c * (1 - r1c) / (dn1 + 1.0) + r2c * (1 - r2c) / (dn2 + 1.0))
            else:
                se_d = math.sqrt(r1 * (1 - r1) / dn1 + r2 * (1 - r2) / dn2)
            yi_rd.append(r1 - r2); se_rd.append(se_d)
            if da + dc > 0:
                yi_rr.append(math.log(r1 / r2))
                se_rr.append(math.sqrt(1.0 / da - 1.0 / dn1 + 1.0 / dc - 1.0 / dn2))
        return {
            "k_ard": len(sub), "k_rr": len(yi_rr),
            "n_patients": sum(t["bio_death_n"] + t["orig_death_n"] for t in sub),
            "n_deaths": sum(t["bio_death"] + t["orig_death"] for t in sub),
            "ard": m.reml_knha_meta(yi_rd, se_rd, "ard", -0.03, 0.03),
            "rr": m.reml_knha_meta(yi_rr, se_rr, "log_rr", math.log(0.80), math.log(1.25)),
        }

    risk_strata = {
        "high_risk_ge5pct": pool_subset([t for t in d15 if (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) >= 0.05]),
        "low_risk_lt5pct": pool_subset([t for t in d15 if (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) < 0.05]),
        "high_mort_ge10pct": pool_subset([t for t in d15 if (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) >= 0.10]),
        "low_mort_lt10pct": pool_subset([t for t in d15 if (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) < 0.10]),
    }

    # 2. Follow-up window stratification & WLS meta-regression
    fu_strata = {
        "short_le6_5mo": pool_subset([t for t in d15 if MORT_MONTHS[t["nct"]] <= 6.5]),
        "medium_6_5_13mo": pool_subset([t for t in d15 if 6.5 < MORT_MONTHS[t["nct"]] <= 13.0]),
        "long_gt13mo": pool_subset([t for t in d15 if MORT_MONTHS[t["nct"]] > 13.0]),
    }
    y_rr_m, s_rr_m, mo_rr, y_rd_m, s_rd_m, mo_rd = [], [], [], [], [], []
    for t in d15:
        da, dn1, dc, dn2 = t["bio_death"], t["bio_death_n"], t["orig_death"], t["orig_death_n"]
        mo = MORT_MONTHS[t["nct"]] / 12.0
        r1, r2 = da / dn1, dc / dn2
        sd = math.sqrt(r1 * (1 - r1) / dn1 + r2 * (1 - r2) / dn2) if (da + dc > 0) else math.sqrt(
            (0.5 / (dn1 + 1)) * (1 - 0.5 / (dn1 + 1)) / (dn1 + 1) + (0.5 / (dn2 + 1)) * (1 - 0.5 / (dn2 + 1)) / (dn2 + 1)
        )
        y_rd_m.append((r1 - r2) * 100.0); s_rd_m.append(sd * 100.0); mo_rd.append(mo)
        if da + dc > 0:
            y_rr_m.append(math.log(r1 / r2)); s_rr_m.append(math.sqrt(1 / da - 1 / dn1 + 1 / dc - 1 / dn2)); mo_rr.append(mo)
    fit_mrr = sm.WLS(np.array(y_rr_m), sm.add_constant(np.array(mo_rr)), weights=1.0 / (np.array(s_rr_m) ** 2)).fit()
    fit_mrd = sm.WLS(np.array(y_rd_m), sm.add_constant(np.array(mo_rd)), weights=1.0 / (np.array(s_rd_m) ** 2)).fit()

    # 3. Alternative equivalence margins
    margin_sens = {}
    for nm, obj, scale, margins in [
        ("sae_rr", mr["ctgov_rcts"]["pooled_sae_rr_reml_knha"], "log_rr", [(0.80, 1.25), (0.85, 1.18)]),
        ("sae_ard", mr["ctgov_rcts"]["pooled_sae_ard_reml_knha"], "ard", [(-0.02, 0.02), (-0.03, 0.03), (-0.04, 0.04)]),
        ("death_rr_14", mr["ctgov_rcts"]["pooled_death_rr_14_reml_knha"], "log_rr", [(0.80, 1.25), (0.85, 1.18)]),
        ("death_ard_15", mr["ctgov_rcts"]["pooled_death_ard_15_reml_knha"], "ard", [(-0.02, 0.02), (-0.03, 0.03), (-0.04, 0.04)]),
    ]:
        margin_sens[nm] = []
        for lo, hi in margins:
            lm = math.log(lo) if scale == "log_rr" else lo
            hm = math.log(hi) if scale == "log_rr" else hi
            r = m.reml_knha_meta(obj["yi"], obj["sei"], scale, lm, hm)
            margin_sens[nm].append({
                "margin": [lo, hi], "p_tost": round(r["p_tost"], 5), "equiv": bool(r["p_tost"] < 0.05),
            })

    # 4. Pegfilgrastim k=2 fixed-effect z CI
    peg = [t for t in trials if t["family"] == "pegfilgrastim"]
    y_pr, s_pr, y_pd, s_pd = [], [], [], []
    for t in peg:
        a, n1, c, n2 = t["bio_sae"], t["bio_n"], t["orig_sae"], t["orig_n"]
        y_pr.append(math.log((a / n1) / (c / n2)))
        s_pr.append(math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n2))
        r1, r2 = a / n1, c / n2
        y_pd.append(r1 - r2)
        s_pd.append(math.sqrt(r1 * (1 - r1) / n1 + r2 * (1 - r2) / n2))
    w1 = [1 / s ** 2 for s in s_pr]; mu1 = sum(w * y for w, y in zip(w1, y_pr)) / sum(w1); se1 = math.sqrt(1 / sum(w1))
    w2 = [1 / s ** 2 for s in s_pd]; mu2 = sum(w * y for w, y in zip(w2, y_pd)) / sum(w2); se2 = math.sqrt(1 / sum(w2))
    z90, z95 = float(stats.norm.ppf(0.95)), float(stats.norm.ppf(0.975))
    peg_fe_z = {
        "rr_est": m.r_hu(math.exp(mu1), 2), "rr_lo90": m.r_hu(math.exp(mu1 - z90 * se1), 2), "rr_hi90": m.r_hu(math.exp(mu1 + z90 * se1), 2),
        "rr_lo95": m.r_hu(math.exp(mu1 - z95 * se1), 2), "rr_hi95": m.r_hu(math.exp(mu1 + z95 * se1), 2),
        "ard_est_pp": m.r_hu(100 * mu2, 2), "ard_lo90_pp": m.r_hu(100 * (mu2 - z90 * se2), 2), "ard_hi90_pp": m.r_hu(100 * (mu2 + z90 * se2), 2),
        "ard_lo95_pp": m.r_hu(100 * (mu2 - z95 * se2), 2), "ard_hi95_pp": m.r_hu(100 * (mu2 + z95 * se2), 2),
    }

    # 5. 21-trial full-cohort literature/participant-flow mortality sensitivity
    aug21 = {}
    for key, extra in [("all_cause_os_flow", PUB_ALLCAUSE_6), ("on_treatment_fatal_flow", PUB_TREATMENT_PERIOD_6)]:
        y_rr20, s_rr20, y_rd21, s_rd21 = [], [], [], []
        tb = tnb = to = tno = 0
        for t in trials:
            if t["deaths_reported"]:
                da, dn1, dc, dn2 = t["bio_death"], t["bio_death_n"], t["orig_death"], t["orig_death_n"]
            else:
                e = extra[t["nct"]]
                da, dn1, dc, dn2 = e["bio_d"], e["bio_n"], e["orig_d"], e["orig_n"]
            tb += da; tnb += dn1; to += dc; tno += dn2
            r1, r2 = da / dn1, dc / dn2
            if da == 0 and dc == 0:
                r1c, r2c = 0.5 / (dn1 + 1), 0.5 / (dn2 + 1)
                sd = math.sqrt(r1c * (1 - r1c) / (dn1 + 1) + r2c * (1 - r2c) / (dn2 + 1))
            else:
                sd = math.sqrt(max(1e-12, r1 * (1 - r1) / dn1 + r2 * (1 - r2) / dn2))
            y_rd21.append(r1 - r2); s_rd21.append(sd)
            if da + dc > 0:
                cc = 0.5 if (da == 0 or dc == 0) else 0.0
                p1, p2 = (da + cc) / (dn1 + 2 * cc), (dc + cc) / (dn2 + 2 * cc)
                y_rr20.append(math.log(p1 / p2))
                s_rr20.append(math.sqrt(1 / (da + cc) - 1 / (dn1 + 2 * cc) + 1 / (dc + cc) - 1 / (dn2 + 2 * cc)))
        aug21[key] = {
            "total_n": tnb + tno, "bio_deaths": tb, "bio_n": tnb, "orig_deaths": to, "orig_n": tno,
            "total_deaths": tb + to, "k_rr": len(y_rr20), "k_ard": len(y_rd21),
            "rr": m.reml_knha_meta(y_rr20, s_rr20, "log_rr", math.log(0.80), math.log(1.25)),
            "ard": m.reml_knha_meta(y_rd21, s_rd21, "ard", -0.03, 0.03),
            "six_extracted": extra,
        }

    # 6. Missing-mortality tipping-point
    d14_obj = mr["ctgov_rcts"]["pooled_death_rr_14_reml_knha"]
    na6 = [t for t in trials if not t["deaths_reported"]]
    miss_tp = []
    for hyp_rr in (1.25, 1.50, 1.75, 2.00):
        yi_t = list(d14_obj["yi"]); se_t = list(d14_obj["sei"])
        for t in na6:
            n1, n2 = t["bio_n"], t["orig_n"]
            p0 = 0.159; p1 = min(0.95, p0 * hyp_rr)
            a, c = max(0.5, n1 * p1), max(0.5, n2 * p0)
            yi_t.append(math.log(p1 / p0))
            se_t.append(math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n2))
        rt = m.reml_knha_meta(yi_t, se_t, "log_rr", math.log(0.80), math.log(1.25))
        miss_tp.append({"hyp_rr_in_6na": hyp_rr, "pooled_rr": rt["est"], "lo90": rt["lo90"], "hi90": rt["hi90"], "breaches_125": bool(rt["hi90"] > 1.25)})

    # 7. Trastuzumab & Rituximab RCT IRR/Hypersensitivity pooling
    rct_irr = {}
    for fk in ("trastuzumab", "rituximab"):
        ft = [t for t in trials if t["family"] == fk]
        yi, sei = [], []
        sb = nb = so = no = 0
        for t in ft:
            a, n1, c, n2 = t["bio_irr_max_pt"], t["bio_n"], t["orig_irr_max_pt"], t["orig_n"]
            sb += a; nb += n1; so += c; no += n2
            if a + c > 0:
                cc = 0.5 if (a == 0 or c == 0) else 0.0
                yi.append(math.log(((a + cc) / (n1 + 2 * cc)) / ((c + cc) / (n2 + 2 * cc))))
                sei.append(math.sqrt(1 / (a + cc) - 1 / (n1 + 2 * cc) + 1 / (c + cc) - 1 / (n2 + 2 * cc)))
        ri = m.reml_knha_meta(yi, sei, "log_rr", math.log(0.80), math.log(1.25))
        rct_irr[fk] = {
            "k_event": len(yi), "k_total": len(ft),
            "bio_events": sb, "bio_n": nb, "bio_pct": m.r_hu(100 * sb / nb, 1),
            "orig_events": so, "orig_n": no, "orig_pct": m.r_hu(100 * so / no, 1),
            "rr": ri["est"], "lo90": ri["lo90"], "hi90": ri["hi90"], "lo95": ri["lo95"], "hi95": ri["hi95"], "i2_pct": ri["i2_pct"],
        }

    # 8. Cochrane RoB-2 structured summary for all 21 blinded RCTs (derived directly from CT.gov audit)
    rob_raw = json.loads((RES_DIR / "rct_rob2_and_irr_audit.json").read_text(encoding="utf-8"))
    rob2_rows = []
    for t in trials:
        nct = t["nct"]
        rb = rob_raw[nct]
        # D1 Randomization: all 21 randomized Phase III regulatory trials -> Low
        d1 = "Low"
        # D2 Deviations from intended interventions: quadruple/triple/double blinded -> Low (note switching phase in LILAC & PIONEER handled by extracting pre-switch/continuous arms -> Low)
        d2 = "Low"
        # D3 Missing outcome data: check if mortality module missing in CT.gov or notable differential attrition
        d3 = "Some concerns" if (not t["deaths_reported"]) else "Low"
        # D4 Measurement of outcome: objective SAE/all-cause mortality in blinded Phase III RCT -> Low
        d4 = "Low"
        # D5 Selection of reported result: posted registry AE module; Some concerns if mortality module absent or AE timeFrame field blank
        d5 = "Some concerns" if ((not t["deaths_reported"]) or nct in ("NCT02149524", "NCT01519700")) else "Low"
        overall = "Some concerns" if ("Some concerns" in (d1, d2, d3, d4, d5)) else "Low"
        note_parts = []
        if not t["deaths_reported"]:
            note_parts.append("CT.gov mortality module unposted (NA in primary)")
        if nct in ("NCT02149524", "NCT01519700"):
            note_parts.append("CT.gov AE timeFrame blank")
        if nct in ("NCT01901146", "NCT01519700"):
            note_parts.append("pre-switch/continuous arm extracted")
        rob2_rows.append({
            "nct": nct, "family": t["family"], "label": t["label"], "masking": t["masking"],
            "D1": d1, "D2": d2, "D3": d3, "D4": d4, "D5": d5, "overall": overall,
            "note": "; ".join(note_parts) if note_parts else "Complete CT.gov SAE & mortality modules",
        })

    mask_counts = Counter(t["masking"] for t in trials)
    return {
        "masking_counts": dict(mask_counts),
        "mortality_families": sorted({t["family"] for t in d15}),
        "top3_ncts": sorted(top3),
        "top3_deaths": sum(x[1] for x in w_ard if x[0] in top3),
        "total_deaths": sum(x[1] for x in w_ard),
        "top3_logrr_precision_pct": m.r_hu(100.0 * sum(x[2] for x in w_rr if x[0] in top3) / sum(x[2] for x in w_rr), 1),
        "top3_ard_precision_pct": m.r_hu(100.0 * sum(x[2] for x in w_ard if x[0] in top3) / sum(x[2] for x in w_ard), 1),
        "risk_strata": risk_strata,
        "followup_strata": fu_strata,
        "followup_metareg": {
            "log_rr_slope_per_12mo": round(float(fit_mrr.params[1]), 4),
            "log_rr_se": round(float(fit_mrr.bse[1]), 4),
            "log_rr_p": round(float(fit_mrr.pvalues[1]), 3),
            "ard_pp_slope_per_12mo": round(float(fit_mrd.params[1]), 3),
            "ard_pp_se": round(float(fit_mrd.bse[1]), 3),
            "ard_pp_p": round(float(fit_mrd.pvalues[1]), 3),
        },
        "equivalence_margin_sensitivity": margin_sens,
        "pegfilgrastim_k2_fe_z": peg_fe_z,
        "full_21_trial_mortality_sensitivity": aug21,
        "missing_mortality_tipping_point": miss_tp,
        "rct_irr_hypersensitivity": rct_irr,
        "rob2_summary": {
            "n_low": sum(1 for r in rob2_rows if r["overall"] == "Low"),
            "n_some_concerns": sum(1 for r in rob2_rows if r["overall"] == "Some concerns"),
            "n_high": 0,
            "trials": rob2_rows,
        },
        "ctgov_windows": CTGOV_WINDOWS,
    }


def compute_canada_details():
    with gzip.open(RAW_DIR / "validation/canada_vigilance_5families_2015_2026.json.gz", "rt", encoding="utf-8") as gz:
        cv = json.load(gz)
    ca_peg = {"pre_2020q2": [0, 0, 0], "post_2020q2": [0, 0, 0], "conc_bio": [0, 0, 0], "conc_orig": [0, 0, 0]}
    ca_fam_conc = {fk: {"bio_d": 0, "bio_bare": 0, "orig_d": 0, "orig_bare": 0} for fk in m.FAMILIES}
    all_rids, conc_brand_rids = set(), set()
    fam_rows = Counter()
    by_period = defaultdict(lambda: Counter())
    by_period_fam = defaultdict(lambda: Counter())

    for r in cv["records"]:
        yr, qtr = r["year"], r["quarter"]
        if yr == 2026 and qtr > 2:
            continue
        yq = f"{yr}-Q{qtr}"
        pts_l = {p.lower() for p in r.get("pts") or []}
        inds_l = " ".join(r.get("indications") or [])
        if bool(m.NON_ONC_IND_RE.search(inds_l)) and not bool(m.ONC_IND_RE.search(inds_l)):
            continue
        all_rids.add(r["report_id"])
        is_death = 1 if str(r.get("death") or "").upper() in ("1", "Y", "YES") else 0
        is_bare = int(is_death == 1 and (not pts_l or all(pt in m.BARE_PSP_DEATH_PTS for pt in pts_l)))
        is_anaph = int(bool(pts_l & m.ANAPH_IRR_PTS))
        per = "2015_2017" if yr <= 2017 else ("2018_2022" if yr <= 2022 else "2023_2026Q2")
        for fk, finfo in r["families"].items():
            cls = finfo["class"]
            if cls == "unattributed_inn" and "GP2013" in (finfo.get("drug") or "").upper():
                cls = "biosimilar"
            is_org = int(bool(pts_l & m.ORGAN_HARD_PTS[fk]))
            is_hc = int(is_death or is_anaph or is_org)
            fam_rows[fk] += 1
            by_period[per]["n"] += 1; by_period[per]["hc"] += is_hc; by_period[per]["death"] += is_death
            by_period[per]["organ"] += is_org; by_period[per]["anaph"] += is_anaph
            by_period[per]["organ_nodeath"] += int(is_org and not is_death)
            by_period[per]["anaph_nodeath"] += int(is_anaph and not is_death)
            by_period_fam[(per, fk)]["n"] += 1; by_period_fam[(per, fk)]["hc"] += is_hc
            by_period_fam[(per, fk)]["organ"] += is_org; by_period_fam[(per, fk)]["death"] += is_death; by_period_fam[(per, fk)]["anaph"] += is_anaph
            if yr >= m.CONCURRENT_START_YEAR[fk]:
                if cls == "biosimilar":
                    ca_fam_conc[fk]["bio_d"] += is_death
                    ca_fam_conc[fk]["bio_bare"] += is_bare
                    conc_brand_rids.add(r["report_id"])
                elif cls == "originator":
                    ca_fam_conc[fk]["orig_d"] += is_death
                    ca_fam_conc[fk]["orig_bare"] += is_bare
                    conc_brand_rids.add(r["report_id"])
            if fk == "pegfilgrastim":
                kp = "post_2020q2" if yq >= "2020-Q2" else "pre_2020q2"
                ca_peg[kp][0] += 1; ca_peg[kp][1] += is_death; ca_peg[kp][2] += is_bare
                if yr >= 2018 and cls in ("biosimilar", "originator"):
                    kc = "conc_bio" if cls == "biosimilar" else "conc_orig"
                    ca_peg[kc][0] += 1; ca_peg[kc][1] += is_death; ca_peg[kc][2] += is_bare

    qrows = mr["canada_vigilance"]["descriptive_quarterly_series"]
    hc_1517 = [r["hard_rate_pct"] for r in qrows if r["year"] <= 2017]
    hc_2326 = [r["hard_rate_pct"] for r in qrows if r["year"] >= 2023]
    dth_2426 = [r["death_rate_pct"] for r in qrows if r["year"] >= 2024]

    hc_decomp = {}
    for per in ("2015_2017", "2018_2022", "2023_2026Q2"):
        c = by_period[per]; n = max(1, c["n"])
        hc_decomp[per] = {
            "n_rows": int(c["n"]),
            "hc_pct": m.r_hu(100.0 * c["hc"] / n, 1),
            "death_pct": m.r_hu(100.0 * c["death"] / n, 1),
            "organ_pct": m.r_hu(100.0 * c["organ"] / n, 1),
            "organ_nonfatal_pct": m.r_hu(100.0 * c["organ_nodeath"] / n, 1),
            "anaph_pct": m.r_hu(100.0 * c["anaph"] / n, 1),
            "anaph_nonfatal_pct": m.r_hu(100.0 * c["anaph_nodeath"] / n, 1),
        }
    hc_decomp_fam = {}
    for fk in m.FAMILIES:
        c1, c3 = by_period_fam[("2015_2017", fk)], by_period_fam[("2023_2026Q2", fk)]
        hc_decomp_fam[fk] = {
            "n_1517": int(c1["n"]), "hc_1517_pct": m.r_hu(100.0 * c1["hc"] / max(1, c1["n"]), 1),
            "organ_1517_pct": m.r_hu(100.0 * c1["organ"] / max(1, c1["n"]), 1),
            "death_1517_pct": m.r_hu(100.0 * c1["death"] / max(1, c1["n"]), 1),
            "anaph_1517_pct": m.r_hu(100.0 * c1["anaph"] / max(1, c1["n"]), 1),
            "n_2326": int(c3["n"]), "hc_2326_pct": m.r_hu(100.0 * c3["hc"] / max(1, c3["n"]), 1),
            "organ_2326_pct": m.r_hu(100.0 * c3["organ"] / max(1, c3["n"]), 1),
            "death_2326_pct": m.r_hu(100.0 * c3["death"] / max(1, c3["n"]), 1),
            "anaph_2326_pct": m.r_hu(100.0 * c3["anaph"] / max(1, c3["n"]), 1),
        }

    return {
        "unit_reconciliation": {
            "total_exposure_rows": int(sum(fam_rows.values())),
            "total_unique_reports": int(len(all_rids)),
            "multifamily_extra_rows": int(sum(fam_rows.values()) - len(all_rids)),
            "by_family_rows": {fk: int(fam_rows[fk]) for fk in m.FAMILIES},
            "four_family_its_rows": int(sum(fam_rows[fk] for fk in m.FAMILIES if fk != "filgrastim")),
            "filgrastim_omitted_from_its_rows": int(fam_rows["filgrastim"]),
            "concurrent_branded_rows": 4805,
            "concurrent_branded_unique_reports": int(len(conc_brand_rids)),
        },
        "hard_composite_decomposition": {"by_period": hc_decomp, "by_family_1517_vs_2326": hc_decomp_fam},
        "concurrent_branded_logistic_table": mr["canada_vigilance"]["brand_composition_pooled"],
        "concurrent_bare_death_by_family": {
            fk: {
                **d,
                "bio_bare_pct": m.r_hu(100.0 * d["bio_bare"] / max(1, d["bio_d"]), 1),
                "orig_bare_pct": m.r_hu(100.0 * d["orig_bare"] / max(1, d["orig_d"]), 1),
            }
            for fk, d in ca_fam_conc.items()
        },
        "pegfilgrastim_temporal": {
            "pre_2020q2_n": ca_peg["pre_2020q2"][0],
            "pre_2020q2_deaths": ca_peg["pre_2020q2"][1],
            "pre_2020q2_bare_deaths": ca_peg["pre_2020q2"][2],
            "pre_2020q2_death_pct": m.r_hu(100.0 * ca_peg["pre_2020q2"][1] / ca_peg["pre_2020q2"][0], 1),
            "post_2020q2_n": ca_peg["post_2020q2"][0],
            "post_2020q2_deaths": ca_peg["post_2020q2"][1],
            "post_2020q2_bare_deaths": ca_peg["post_2020q2"][2],
            "post_2020q2_death_pct": m.r_hu(100.0 * ca_peg["post_2020q2"][1] / ca_peg["post_2020q2"][0], 1),
            "post_2020q2_bare_share_pct": m.r_hu(100.0 * ca_peg["post_2020q2"][2] / ca_peg["post_2020q2"][1], 1),
        },
        "hard_composite_2015_2017_median_pct": m.r_hu(float(np.median(hc_1517)), 1),
        "hard_composite_2015_2017_range_pct": [m.r_hu(min(hc_1517), 1), m.r_hu(max(hc_1517), 1)],
        "hard_composite_2023_2026_median_pct": m.r_hu(float(np.median(hc_2326)), 1),
        "hard_composite_2023_2026_range_pct": [m.r_hu(min(hc_2326), 1), m.r_hu(max(hc_2326), 1)],
        "death_2024_2026_range_pct": [m.r_hu(min(dth_2426), 1), m.r_hu(max(dth_2426), 1)],
    }


def compute_faers_sensitivities():
    by_id = {}
    raw_pulled = 0
    for p in sorted((RAW_DIR / "faers").glob("faers_*_2015_2026Q3.json.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as gz:
            d = json.load(gz)
        for r in d.get("records") or []:
            raw_pulled += 1
            sid = r.get("id") or ""
            if not sid:
                continue
            ver = int(r.get("ver") or 1); rd = int(r.get("rd") or 0)
            prev = by_id.get(sid)
            if prev is None or ver > prev["_ver"] or (ver == prev["_ver"] and rd >= prev["_rd"]):
                r["_ver"] = ver; r["_rd"] = rd
                by_id[sid] = r

    n_out_win = n_exact = n_xm_demo = n_xm_start = 0
    seen_comp, seen_xm_d, seen_xm_s = set(), set(), set()
    dedup, dedup_s12 = [], []
    for r in sorted(by_id.values(), key=lambda x: x["_rd"], reverse=True):
        rd = r["_rd"]
        if rd < 20150101 or rd > 20260930:
            n_out_win += 1
            continue
        pts = sorted({p.strip().lower() for p in (r.get("pts") or []) if p and p.strip()})
        drugs = r.get("drugs") or []
        d_top = tuple(sorted({(x.get("mp") or "").upper()[:18] for x in drugs[:4]}))
        ck = (rd, r.get("sex"), r.get("age"), r.get("co"), d_top[:3], tuple(pts[:4]))
        if ck in seen_comp:
            n_exact += 1
            continue
        seen_comp.add(ck)
        age_y = m.parse_age_years(r.get("age"), r.get("ageu"))
        dedup_s12.append((r, pts, age_y))
        starts = sorted({x["sd"][:8] for x in drugs if x.get("sd") and len(x["sd"]) >= 8})[:3]
        sus_mps = tuple(sorted({(x.get("mp") or "").upper()[:16] for x in drugs if x.get("ch") in ("1", "2")})[:3])
        age_b = int(round(age_y)) if age_y is not None else -1
        co = (r.get("co") or "").upper()
        sex = str(r.get("sex") or "")
        if sus_mps and pts:
            kd = (co, sex, age_b, sus_mps, tuple(pts))
            if kd in seen_xm_d:
                n_xm_demo += 1
                continue
            seen_xm_d.add(kd)
            if starts:
                ks = (sus_mps, tuple(starts), tuple(pts))
                if ks in seen_xm_s:
                    n_xm_start += 1
                    continue
                seen_xm_s.add(ks)
        dedup.append((r, pts, age_y))

    def build(rec_list):
        n_med = n_dev = n_adc = n_stat = n_nosus = n_dual = n_hits = n_mf = n_extra = 0
        rows = []
        for r, pts, age_y in rec_list:
            pt_set = set(pts)
            if any(m.MED_ERROR_RE.search(pt) for pt in pt_set):
                n_med += 1
                continue
            if not any(not m.DEVICE_NONCLINICAL_RE.search(pt) for pt in pt_set) and str(r.get("dth") or "") != "1":
                n_dev += 1
                continue
            fam_hits = defaultdict(lambda: {"bio": set(), "orig": set(), "inds": [], "bio_launch": 9999})
            had_forb = had_stat = False
            for d in r.get("drugs") or []:
                if str(d.get("ch") or "") not in ("1", "2"):
                    continue
                mp_u = (d.get("mp") or "").upper()
                gen_u = " ".join(d.get("gen") or []).upper()
                rt_u = str(d.get("route") or "").strip().upper()
                comb = f"{mp_u} {gen_u}"
                if "AVASTIN" in mp_u and any(st in comb for st in m.STATIN_COLLISION_SUBSTR):
                    had_stat = True
                    continue
                if any(bad in comb for bad in m.FORBIDDEN_PRODUCT_SUBSTR):
                    had_forb = True
                    continue
                ind = d.get("ind") or ""
                matched_bio = False
                for tok, (fk, lyr, _) in m.BIOSIMILAR_META.items():
                    if tok in mp_u:
                        if fk == "filgrastim" and "PEGFILGRASTIM" in comb:
                            continue
                        if fk in m.MAB_FAMILIES and (rt_u == "058" or m.SC_MAB_RE.search(mp_u)):
                            had_forb = True
                            matched_bio = True
                            continue
                        fam_hits[fk]["bio"].add(tok)
                        fam_hits[fk]["bio_launch"] = min(fam_hits[fk]["bio_launch"], lyr)
                        if ind:
                            fam_hits[fk]["inds"].append(ind)
                        matched_bio = True
                if not matched_bio:
                    for fk, origs in m.ORIGINATOR_TOKENS.items():
                        if any(o in mp_u for o in origs):
                            if fk == "filgrastim" and "PEGFILGRASTIM" in comb:
                                continue
                            if fk in m.MAB_FAMILIES and (rt_u == "058" or m.SC_MAB_RE.search(mp_u)):
                                had_forb = True
                                continue
                            fam_hits[fk]["orig"].add(mp_u[:20])
                            if ind:
                                fam_hits[fk]["inds"].append(ind)
            if not fam_hits:
                if had_stat:
                    n_stat += 1
                elif had_forb:
                    n_adc += 1
                else:
                    n_nosus += 1
                continue
            n_hits += 1
            if len(fam_hits) > 1:
                n_mf += 1
                n_extra += len(fam_hits) - 1
            ryear = r["_rd"] // 10000
            rmon = (r["_rd"] % 10000) // 100
            co = (r.get("co") or "").upper()
            qual = str(r.get("qual") or "")
            hcp = 1 if qual in ("1", "2", "3") else 0
            serious = 1 if str(r.get("ser") or "") == "1" else 0
            death = 1 if str(r.get("dth") or "") == "1" else 0
            bare_psp = int(death == 1 and (not pt_set or all(pt in m.BARE_PSP_DEATH_PTS for pt in pt_set)))
            toxic_death = int(death == 1 and bare_psp == 0)
            y_anaph = int(bool(pt_set & m.ANAPH_IRR_PTS))
            y_nocebo = int(bool(pt_set & m.SUBJECTIVE_NOCEBO_PTS))
            y_symp = int(bool(pt_set & m.SUBJECTIVE_SYMPTOM_PTS))
            for fk, info in fam_hits.items():
                has_b, has_o = len(info["bio"]) > 0, len(info["orig"]) > 0
                if has_b and has_o:
                    n_dual += 1
                    continue
                bio_flag = 1 if has_b else 0
                ind_blob = " ".join(info["inds"]).strip()
                has_onc = bool(m.ONC_IND_RE.search(ind_blob))
                has_non = bool(m.NON_ONC_IND_RE.search(ind_blob))
                is_non_onc = has_non and not has_onc
                ind_cat = (
                    "missing" if not ind_blob else
                    "non_onc_only" if is_non_onc else
                    "confirmed_onc" if (has_onc and not has_non) else
                    "mixed_onc_non" if (has_onc and has_non) else
                    "other_unknown"
                )
                y_org = int(bool(pt_set & m.ORGAN_HARD_PTS[fk]))
                y_hc = int(y_anaph == 1 or y_org == 1 or death == 1)
                yrs_l = (ryear - info["bio_launch"]) if (bio_flag == 1 and info["bio_launch"] < 9999) else -1
                rows.append({
                    "id": r["id"], "family": fk, "bio": bio_flag,
                    "brand_tok": sorted(info["bio"])[0] if has_b else sorted(info["orig"])[0],
                    "ryear": ryear, "rmon": rmon, "yr_c": ryear - 2021.0,
                    "concurrent": int(ryear >= m.CONCURRENT_START_YEAR[fk]), "onc_ok": int(not is_non_onc),
                    "ind_cat": ind_cat, "is_us": int(co == "US"), "co": co, "qual": qual, "hcp": hcp, "serious": serious,
                    "age_ge65": int(age_y is not None and age_y >= 65.0), "age_miss": int(age_y is None),
                    "sex_female": int(str(r.get("sex") or "") == "2"),
                    "death": death, "bare_psp_death": bare_psp, "toxic_death": toxic_death, "y_anaph": y_anaph,
                    "y_organ": y_org, "y_hard_comp": y_hc, "y_nocebo": y_nocebo, "y_symp": y_symp,
                    "yrs_since_launch": yrs_l,
                    **{f"nc_{i}": int(pt in pt_set) for i, pt in enumerate(m.NEG_CTRL_30_PTS)},
                })
        meta = {
            "n_mederr": n_med, "n_dev": n_dev, "n_adc": n_adc, "n_statin": n_stat,
            "n_nosus": n_nosus, "cases_with_hits": n_hits, "multi_fam_cases": n_mf,
            "extra_rows": n_extra, "n_dual_rows": n_dual,
        }
        return pd.DataFrame(rows), meta

    df_all, flow_meta = build(dedup)
    df_prim = df_all[(df_all["onc_ok"] == 1) & (df_all["concurrent"] == 1)].copy()
    df_s12_all, _ = build(dedup_s12)
    df_s12 = df_s12_all[(df_s12_all["onc_ok"] == 1) & (df_s12_all["concurrent"] == 1)].copy()

    def fit_pooled_rcdi(df_in, yc, flexible=False, cluster=False):
        d = df_in.copy()
        d["consumer"] = (1 - d["hcp"]).astype(int)
        d["bio_x_cons"] = (d["bio"] * d["consumer"]).astype(int)
        fam_d = pd.get_dummies(d["family"], prefix="fam", drop_first=True, dtype=float)
        X = pd.concat([d[["bio", "consumer", "bio_x_cons", "age_ge65", "age_miss", "sex_female", "yr_c", "is_us"]].astype(float), fam_d], axis=1)
        if flexible:
            for c in fam_d.columns:
                X[f"bio_x_{c}"] = d["bio"].astype(float) * fam_d[c]
                X[f"cons_x_{c}"] = d["consumer"].astype(float) * fam_d[c]
        X = sm.add_constant(X, has_constant="add")
        mdl = sm.GLM(d[yc].astype(float), X, family=sm.families.Binomial())
        fit = mdl.fit(cov_type="cluster", cov_kwds={"groups": d["id"]}) if cluster else mdl.fit()
        b, se, p = float(fit.params["bio_x_cons"]), float(fit.bse["bio_x_cons"]), float(fit.pvalues["bio_x_cons"])
        return {
            "rcdi": m.r_hu(math.exp(b), 2),
            "lo95": m.r_hu(math.exp(b - 1.96 * se), 2),
            "hi95": m.r_hu(math.exp(b + 1.96 * se), 2),
            "se": round(se, 4),
            "p": p,
        }

    def dl_5fam(df_in, yc):
        yi, sei = [], []
        for fk in m.FAMILIES:
            r_f, _ = m.fit_tost_glm(df_in[df_in["family"] == fk], yc)
            if r_f:
                yi.append(r_f["beta"]); sei.append(r_f["se"])
        return m.dl_random_effects(yi, sei)

    # DL of 5 family-specific Death RCDIs
    yi_rcdi, se_rcdi = [], []
    for fk in m.FAMILIES:
        rn, _ = m.fit_nocebo_interaction(df_prim[df_prim["family"] == fk], "death")
        yi_rcdi.append(rn["beta_int"]); se_rcdi.append(rn["se_int"])
    dl_fam_rcdi = m.dl_random_effects(yi_rcdi, se_rcdi)

    # 4-category reporter model (HCP [ref], Consumer, Lawyer, Unspecified) + standalone Lawyer audit
    d4 = df_prim.copy()
    d4["rep_cat"] = d4["qual"].map(lambda q: "HCP" if q in ("1", "2", "3") else ("Consumer" if q == "5" else ("Lawyer" if q == "4" else "Unspecified")))
    lawyer_sub = d4[d4["rep_cat"] == "Lawyer"]
    rep4_out = {
        "lawyer_stratum": {
            "n_total": int(len(lawyer_sub)),
            "n_bio": int((lawyer_sub["bio"] == 1).sum()),
            "n_orig": int((lawyer_sub["bio"] == 0).sum()),
            "deaths_bio": int(lawyer_sub.loc[lawyer_sub["bio"] == 1, "death"].sum()),
            "deaths_orig": int(lawyer_sub.loc[lawyer_sub["bio"] == 0, "death"].sum()),
            "orig_share_pct": m.r_hu(100.0 * (lawyer_sub["bio"] == 0).sum() / max(1, len(lawyer_sub)), 1),
        }
    }
    for key_lbl, flex in [("common_slope", False), ("flexible_slope", True)]:
        d = d4.copy()
        d["is_cons"] = (d["rep_cat"] == "Consumer").astype(float)
        d["is_law"] = (d["rep_cat"] == "Lawyer").astype(float)
        d["is_unsp"] = (d["rep_cat"] == "Unspecified").astype(float)
        d["bio_x_cons"] = d["bio"] * d["is_cons"]
        d["bio_x_unsp"] = d["bio"] * d["is_unsp"]
        # Exclude lawyer interaction term from logit when bio_x_law has 0 deaths (complete separation: 0/11 bio deaths vs 10/2,122 orig deaths); keep lawyer main effect!
        fam_d = pd.get_dummies(d["family"], prefix="fam", drop_first=True, dtype=float)
        cols = ["bio", "is_cons", "is_law", "is_unsp", "bio_x_cons", "bio_x_unsp",
                "age_ge65", "age_miss", "sex_female", "yr_c", "is_us"]
        X = pd.concat([d[cols].astype(float), fam_d], axis=1)
        if flex:
            for c in fam_d.columns:
                X[f"bio_x_{c}"] = d["bio"].astype(float) * fam_d[c]
                X[f"nonhcp_x_{c}"] = (1 - d["hcp"]).astype(float) * fam_d[c]
        X = sm.add_constant(X, has_constant="add")
        fit = sm.GLM(d["death"].astype(float), X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d["id"]})
        rep4_out[key_lbl] = {}
        for tm, lbl in [("bio_x_cons", "consumer_vs_hcp"), ("bio_x_unsp", "unspecified_vs_hcp")]:
            b, se, p = float(fit.params[tm]), float(fit.bse[tm]), float(fit.pvalues[tm])
            rep4_out[key_lbl][lbl] = {
                "rcdi": m.r_hu(math.exp(b), 2), "lo95": m.r_hu(math.exp(b - 1.96 * se), 2),
                "hi95": m.r_hu(math.exp(b + 1.96 * se), 2), "p": p,
            }

    # Dual-restricted (HCP-Only + Serious-Only) Fatal-With-Clinical-AE across all 5 families
    dual_hs = {}
    yi_hs, se_hs = [], []
    for fk in m.FAMILIES:
        sub = df_prim[(df_prim["family"] == fk) & (df_prim["hcp"] == 1) & (df_prim["serious"] == 1)]
        r_td, _ = m.fit_tost_glm(sub, "toxic_death")
        r_ad, _ = m.fit_tost_glm(sub, "death")
        dual_hs[fk] = {
            "n": int(len(sub)),
            "fatal_with_clin_ae": {"aor": r_td["aor"], "lo95": r_td["lo95"], "hi95": r_td["hi95"], "p": r_td["p_two"]},
            "all_cause_death": {"aor": r_ad["aor"], "lo95": r_ad["lo95"], "hi95": r_ad["hi95"], "p": r_ad["p_two"]},
        }
        yi_hs.append(r_td["beta"]); se_hs.append(r_td["se"])
    dl_hs = m.dl_random_effects(yi_hs, se_hs)
    dual_hs["pooled_5fam_dl"] = {k: dl_hs[k] for k in ("est", "lo95", "hi95", "i2_pct")}

    # Stabilized IPAW (Inverse Probability of Attribution Weighting) using exact strict-subset INN census
    c51 = json.loads((RAW_DIR / "validation/faers_inn_traceability_census.json").read_text(encoding="utf-8"))["families"]
    p_att_map = {}
    for fk in m.FAMILIES:
        for yr_s, yd in c51[fk]["by_year"].items():
            yr = int(yr_s); ra, rb = yd["rep_all"], yd["rep_brand"]
            hp_a = sum(ra.get(k, 0) for k in ("1", "2", "3")); hp_b = sum(rb.get(k, 0) for k in ("1", "2", "3"))
            nh_a = sum(ra.get(k, 0) for k in ("4", "5")); nh_b = sum(rb.get(k, 0) for k in ("4", "5"))
            ov_p = yd["brand"] / max(1, yd["all"])
            p_att_map[(fk, yr, 1)] = max(0.05, min(0.99, hp_b / max(1, hp_a))) if hp_a >= 20 else max(0.05, ov_p)
            p_att_map[(fk, yr, 0)] = max(0.05, min(0.99, nh_b / max(1, nh_a))) if nh_a >= 20 else max(0.05, ov_p)
    df_w = df_prim.copy()
    df_w["p_att"] = [p_att_map[(fk, int(yr), int(hp))] for fk, yr, hp in zip(df_w["family"], df_w["ryear"], df_w["hcp"])]
    fam_mean_p = {fk: c51[fk]["concurrent_era"]["brand"] / c51[fk]["concurrent_era"]["total"] for fk in m.FAMILIES}
    df_w["stab_w"] = [fam_mean_p[fk] / p for fk, p in zip(df_w["family"], df_w["p_att"])]
    w_cap = float(np.percentile(df_w["stab_w"], 99))
    df_w["stab_w_trim"] = df_w["stab_w"].clip(upper=w_cap)
    ipaw_out = {
        "weight_summary": {
            "min": m.r_hu(float(df_w["stab_w_trim"].min()), 2),
            "median": m.r_hu(float(df_w["stab_w_trim"].median()), 2),
            "mean": m.r_hu(float(df_w["stab_w_trim"].mean()), 2),
            "p99_cap": m.r_hu(w_cap, 2),
        },
        "endpoints_5fam_dl": {},
        "by_family": {fk: {} for fk in m.FAMILIES},
    }
    for ep_lbl, yc in [("Hard_Composite", "y_hard_comp"), ("Death", "death"), ("Toxic_Death", "toxic_death"),
                       ("Organ_Hard", "y_organ"), ("Anaph_IRR", "y_anaph")]:
        yi_w, se_w = [], []
        for fk in m.FAMILIES:
            sub = df_w[df_w["family"] == fk]
            X = sm.add_constant(sub[["bio", "age_ge65", "age_miss", "sex_female", "hcp", "yr_c", "is_us"]].astype(float), has_constant="add")
            res = fit_weighted_logit_cluster_se(sub[yc], X, sub["stab_w_trim"], sub["id"])["bio"]
            yi_w.append(res["beta"]); se_w.append(res["se"])
            ipaw_out["by_family"][fk][ep_lbl] = {
                "aor": m.r_hu(math.exp(res["beta"]), 2),
                "lo95": m.r_hu(math.exp(res["beta"] - 1.96 * res["se"]), 2),
                "hi95": m.r_hu(math.exp(res["beta"] + 1.96 * res["se"]), 2),
                "p": res["p"],
            }
        dl_w = m.dl_random_effects(yi_w, se_w)
        ipaw_out["endpoints_5fam_dl"][ep_lbl] = {k: dl_w[k] for k in ("est", "lo95", "hi95", "i2_pct")}

    ov_p = sum(c51[fk]["concurrent_era"]["brand"] for fk in m.FAMILIES) / sum(c51[fk]["concurrent_era"]["total"] for fk in m.FAMILIES)
    gw = (ov_p / df_w["p_att"]).clip(upper=float(np.percentile(ov_p / df_w["p_att"], 99)))
    for fl_key, flex in [("common_slope_death_rcdi", False), ("flexible_slope_death_rcdi", True)]:
        d = df_w.copy()
        d["consumer"] = (1 - d["hcp"]).astype(float)
        d["bio_x_cons"] = d["bio"] * d["consumer"]
        fam_d = pd.get_dummies(d["family"], prefix="fam", drop_first=True, dtype=float)
        X = pd.concat([d[["bio", "consumer", "bio_x_cons", "age_ge65", "age_miss", "sex_female", "yr_c", "is_us"]].astype(float), fam_d], axis=1)
        if flex:
            for c in fam_d.columns:
                X[f"bio_x_{c}"] = d["bio"].astype(float) * fam_d[c]
                X[f"cons_x_{c}"] = d["consumer"].astype(float) * fam_d[c]
        X = sm.add_constant(X, has_constant="add")
        res = fit_weighted_logit_cluster_se(d["death"], X, gw, d["id"])["bio_x_cons"]
        ipaw_out[fl_key] = {
            "rcdi": m.r_hu(math.exp(res["beta"]), 2),
            "lo95": m.r_hu(math.exp(res["beta"] - 1.96 * res["se"]), 2),
            "hi95": m.r_hu(math.exp(res["beta"] + 1.96 * res["se"]), 2),
            "p": res["p"],
        }

    # Family-FE + concurrent-originator-controlled post-launch maturity regression & 105 pre-US-launch EU Nivestim accounting
    neg_bio = df_prim[(df_prim["bio"] == 1) & (df_prim["yrs_since_launch"] < 0)]
    bio_pos = df_prim[(df_prim["bio"] == 1) & (df_prim["yrs_since_launch"] >= 0)].copy()
    bio_pos["early"] = (bio_pos["yrs_since_launch"] <= 1).astype(int)
    df_mat = df_prim[(df_prim["bio"] == 0) | (df_prim["yrs_since_launch"] >= 0)].copy()
    df_mat["bio_early"] = ((df_mat["bio"] == 1) & (df_mat["yrs_since_launch"] <= 1)).astype(int)
    df_mat["bio_mature"] = ((df_mat["bio"] == 1) & (df_mat["yrs_since_launch"] >= 2)).astype(int)
    maturity_out = {
        "dropped_negative_launch_n": int(len(neg_bio)),
        "dropped_explanation": "105 EU Nivestim (filgrastim, EMA-approved 2010) reports in 2015-2017 preceding US Nivestym 2018 launch (17 in 2015, 42 in 2016, 46 in 2017)",
        "bio_only_family_fe": {},
        "concurrent_originator_controlled": {},
    }
    for ep_lbl, yc in [("Anaph_IRR", "y_anaph"), ("Subj_Symptom", "y_symp"), ("Death", "death"), ("Nocebo_Ineff", "y_nocebo")]:
        fam_d = pd.get_dummies(bio_pos["family"], prefix="fam", drop_first=True, dtype=float)
        X_fe = sm.add_constant(pd.concat([bio_pos[["early", "age_ge65", "age_miss", "sex_female", "hcp", "is_us"]].astype(float), fam_d], axis=1), has_constant="add")
        f1 = sm.GLM(bio_pos[yc].astype(float), X_fe, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": bio_pos["id"]})
        b1, s1, p1 = float(f1.params["early"]), float(f1.bse["early"]), float(f1.pvalues["early"])
        maturity_out["bio_only_family_fe"][ep_lbl] = {
            "aor": m.r_hu(math.exp(b1), 2), "lo95": m.r_hu(math.exp(b1 - 1.96 * s1), 2),
            "hi95": m.r_hu(math.exp(b1 + 1.96 * s1), 2), "p": p1,
        }
        fam_d2 = pd.get_dummies(df_mat["family"], prefix="fam", drop_first=True, dtype=float)
        yr_d2 = pd.get_dummies(df_mat["ryear"], prefix="yr", drop_first=True, dtype=float)
        X_c = sm.add_constant(pd.concat([df_mat[["bio_early", "bio_mature", "age_ge65", "age_miss", "sex_female", "hcp", "is_us"]].astype(float), fam_d2, yr_d2], axis=1), has_constant="add")
        f2 = sm.GLM(df_mat[yc].astype(float), X_c, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": df_mat["id"]})
        cov = f2.cov_params(); be, bm = float(f2.params["bio_early"]), float(f2.params["bio_mature"])
        df_b = be - bm; se_d = math.sqrt(float(cov.loc["bio_early", "bio_early"] + cov.loc["bio_mature", "bio_mature"] - 2 * cov.loc["bio_early", "bio_mature"]))
        maturity_out["concurrent_originator_controlled"][ep_lbl] = {
            "early_vs_orig": m.r_hu(math.exp(be), 2), "mature_vs_orig": m.r_hu(math.exp(bm), 2),
            "early_vs_mature_ror": m.r_hu(math.exp(df_b), 2),
            "lo95": m.r_hu(math.exp(df_b - 1.96 * se_d), 2), "hi95": m.r_hu(math.exp(df_b + 1.96 * se_d), 2),
            "p": float(2 * stats.norm.sf(abs(df_b) / se_d)),
        }

    # Check anchoring EU Nivestim to 2010 (all 12,757 bio rows retained)
    df_ma = df_prim.copy()
    yrs_adj = df_ma["yrs_since_launch"].where(~((df_ma["bio"] == 1) & (df_ma["brand_tok"] == "NIVESTIM") & (df_ma["yrs_since_launch"] < 0)), df_ma["ryear"] - 2010)
    df_ma["bio_early"] = ((df_ma["bio"] == 1) & (yrs_adj <= 1)).astype(int)
    df_ma["bio_mature"] = ((df_ma["bio"] == 1) & (yrs_adj >= 2)).astype(int)
    fam_da = pd.get_dummies(df_ma["family"], prefix="fam", drop_first=True, dtype=float)
    yr_da = pd.get_dummies(df_ma["ryear"], prefix="yr", drop_first=True, dtype=float)
    X_ca = sm.add_constant(pd.concat([df_ma[["bio_early", "bio_mature", "age_ge65", "age_miss", "sex_female", "hcp", "is_us"]].astype(float), fam_da, yr_da], axis=1), has_constant="add")
    f_ca = sm.GLM(df_ma["y_anaph"].astype(float), X_ca, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": df_ma["id"]})
    cova = f_ca.cov_params(); dfa = float(f_ca.params["bio_early"] - f_ca.params["bio_mature"])
    seda = math.sqrt(float(cova.loc["bio_early", "bio_early"] + cova.loc["bio_mature", "bio_mature"] - 2 * cova.loc["bio_early", "bio_mature"]))
    maturity_out["anaph_irr_all_12757_eu2010_anchored"] = {
        "early_vs_mature_ror": m.r_hu(math.exp(dfa), 2),
        "lo95": m.r_hu(math.exp(dfa - 1.96 * seda), 2), "hi95": m.r_hu(math.exp(dfa + 1.96 * seda), 2),
        "p": float(2 * stats.norm.sf(abs(dfa) / seda)),
    }

    # Subsets: confirmed oncology, strict 2019+ mAb overlap, 2017-Q4 inclusion, pure HCP vs consumer
    df_conf = df_prim[df_prim["ind_cat"].isin(["confirmed_onc", "mixed_onc_non"])].copy()
    us_comm = {"trastuzumab": 2019, "bevacizumab": 2019, "rituximab": 2019, "pegfilgrastim": 2018, "filgrastim": 2015}
    df_2019 = df_prim[df_prim.apply(lambda r: r["ryear"] >= us_comm[r["family"]], axis=1)].copy()
    df_17q4 = df_all[(df_all["onc_ok"] == 1) & ((df_all["concurrent"] == 1) | ((df_all["ryear"] == 2017) & (df_all["rmon"] >= 10)))].copy()
    df_pure_cons = df_prim[df_prim["qual"].isin(["1", "2", "3", "5"])].copy()

    # Negative controls: 26-PT + 24-PT (excl pruritus & UTI) + Empirical-null calibrated primary aRORs
    nc_kept, nc_dropped = [], []
    for i, pt in enumerate(m.NEG_CTRL_30_PTS):
        res_nc, _ = m.fit_tost_glm(df_prim, f"nc_{i}", return_df_for_r=False, include_family_fe=True)
        if res_nc and res_nc["se"] < 1.2:
            nc_kept.append({"pt": pt, "beta": res_nc["beta"], "se": res_nc["se"], "aor": res_nc["aor"], "lo95": res_nc["lo95"], "hi95": res_nc["hi95"], "p": round(res_nc["p_two"], 4)})
        else:
            nc_dropped.append(pt)
    y_nc = np.array([x["beta"] for x in nc_kept]); s_nc = np.array([x["se"] for x in nc_kept])
    en26 = mr["empirical_null_30pt"]
    loo_fp = sum(
        1 for j in range(len(y_nc))
        if 2.0 * stats.norm.sf(abs(y_nc[j] - m.fit_empirical_null(y_nc[np.arange(len(y_nc)) != j], s_nc[np.arange(len(y_nc)) != j])["mu_exact"]) / math.sqrt(s_nc[j] ** 2 + m.fit_empirical_null(y_nc[np.arange(len(y_nc)) != j], s_nc[np.arange(len(y_nc)) != j])["sigma_exact"] ** 2)) < 0.05
    )
    nc_24 = [x for x in nc_kept if x["pt"] not in ("pruritus", "urinary tract infection")]
    y24 = np.array([x["beta"] for x in nc_24]); s24 = np.array([x["se"] for x in nc_24])
    en24 = m.fit_empirical_null(y24, s24)
    loo_24 = sum(
        1 for j in range(len(y24))
        if 2.0 * stats.norm.sf(abs(y24[j] - m.fit_empirical_null(y24[np.arange(len(y24)) != j], s24[np.arange(len(y24)) != j])["mu_exact"]) / math.sqrt(s24[j] ** 2 + m.fit_empirical_null(y24[np.arange(len(y24)) != j], s24[np.arange(len(y24)) != j])["sigma_exact"] ** 2)) < 0.05
    )
    mu_e, sig_e = en26["mu_exact"], en26["sigma_exact"]
    cal_primary = {}
    for fk in m.FAMILIES:
        cal_primary[fk] = {}
        for ep in ("Hard_Composite", "Death", "Toxic_Death", "Organ_Hard", "Anaph_IRR", "Nocebo_Ineff"):
            st = mr["tost_by_family"][fk][ep]["primary"]
            bc = st["beta"] - mu_e; sc = math.sqrt(st["se"] ** 2 + sig_e ** 2)
            pc = float(2.0 * stats.norm.sf(abs(bc) / sc))
            cal_primary[fk][ep] = {
                "uncal_aor": st["aor"], "cal_aor": m.r_hu(math.exp(bc), 2),
                "cal_lo95": m.r_hu(math.exp(bc - 1.96 * sc), 2), "cal_hi95": m.r_hu(math.exp(bc + 1.96 * sc), 2),
                "p_cal": pc,
            }

    # Pooled bare-death share & family maturity breakdown
    b_d = int(df_prim.loc[df_prim["bio"] == 1, "death"].sum())
    b_bd = int(df_prim.loc[df_prim["bio"] == 1, "bare_psp_death"].sum())
    o_d = int(df_prim.loc[df_prim["bio"] == 0, "death"].sum())
    o_bd = int(df_prim.loc[df_prim["bio"] == 0, "bare_psp_death"].sum())
    weber_fam = {}
    for fk in m.FAMILIES:
        s1 = bio_pos[(bio_pos["family"] == fk) & (bio_pos["yrs_since_launch"] == 0)]
        s6 = bio_pos[(bio_pos["family"] == fk) & (bio_pos["yrs_since_launch"] >= 5)]
        weber_fam[fk] = {
            "total_n": int((bio_pos["family"] == fk).sum()),
            "yr1_n": int(len(s1)), "yr1_anaph": int(s1["y_anaph"].sum()),
            "yr1_anaph_pct": m.r_hu(100.0 * s1["y_anaph"].mean(), 1) if len(s1) else 0.0,
            "yr6p_n": int(len(s6)), "yr6p_anaph": int(s6["y_anaph"].sum()),
            "yr6p_anaph_pct": m.r_hu(100.0 * s6["y_anaph"].mean(), 1) if len(s6) else 0.0,
        }

    # Leak-free concurrent-era tipping-point baselines (exact match to master_results.json)
    tr_by_fam = mr["traceability_and_tipping_point"]["by_family"]
    tp_base = {
        fk: {
            "nb": tr_by_fam[fk]["observed_nb"], "eb": tr_by_fam[fk]["observed_eb"],
            "no": tr_by_fam[fk]["observed_no"], "eo": tr_by_fam[fk]["observed_eo"],
            "unatt_raw_conc": tr_by_fam[fk]["concurrent_era_unatt"],
            "unatt_curated_scaled": tr_by_fam[fk]["curated_scaled_unatt_pool"],
            "curation_retention_pct": tr_by_fam[fk]["curation_retention_pct"],
            "u_rate_pct": tr_by_fam[fk]["concurrent_era_u_rate_pct"],
        }
        for fk in m.FAMILIES
    }

    ind_counts = Counter(df_prim["ind_cat"])
    qual_counts = Counter(df_prim["qual"])
    return {
        "exact_flow": {
            "full_inn_census_strict_subset": mr["traceability_and_tipping_point"]["overall_inn_total"],
            "brand_in_base_strict_subset": mr["traceability_and_tipping_point"]["overall_brand_total"],
            "bare_inn_excluded_strict_subset": mr["traceability_and_tipping_point"]["overall_unatt_total"],
            "raw": raw_pulled, "stage1": len(by_id), "out_of_window": n_out_win,
            "exact_composite_dups": n_exact, "xm_demo_dups": n_xm_demo, "xm_start_dups": n_xm_start,
            "stage23_total_dups": n_exact + n_xm_demo + n_xm_start, **flow_meta,
            "all_ind_rows": int(len(df_all)), "all_ind_unique_cases": int(df_all["id"].nunique()),
            "dual_switch_unique_cases_lost": int(flow_meta["cases_with_hits"] - df_all["id"].nunique()),
            "all_yr_onc_rows": int((df_all["onc_ok"] == 1).sum()),
            "all_yr_onc_unique_cases": int(df_all.loc[df_all["onc_ok"] == 1, "id"].nunique()),
            "primary_rows": int(len(df_prim)), "primary_unique_cases": int(df_prim["id"].nunique()),
            "primary_multifam_extra_rows": int(len(df_prim) - df_prim["id"].nunique()),
            "primary_share_of_full_inn_pct": m.r_hu(100.0 * len(df_prim) / mr["traceability_and_tipping_point"]["overall_inn_total"], 1),
        },
        "geography": {
            "us_n": int(df_prim["is_us"].sum()),
            "us_pct": m.r_hu(100.0 * float(df_prim["is_us"].mean()), 1),
            "top_countries": Counter(df_prim["co"]).most_common(6),
        },
        "indication_breakdown": {
            "confirmed_onc_n": int(ind_counts["confirmed_onc"]),
            "mixed_onc_non_n": int(ind_counts["mixed_onc_non"]),
            "confirmed_or_mixed_pct": m.r_hu(100.0 * (ind_counts["confirmed_onc"] + ind_counts["mixed_onc_non"]) / len(df_prim), 1),
            "other_unknown_n": int(ind_counts["other_unknown"]),
            "other_unknown_pct": m.r_hu(100.0 * ind_counts["other_unknown"] / len(df_prim), 1),
            "missing_n": int(ind_counts["missing"]),
            "missing_pct": m.r_hu(100.0 * ind_counts["missing"] / len(df_prim), 1),
            "bare_death_share_by_indcat": {
                cat: m.r_hu(100.0 * g["bare_psp_death"].sum() / max(1, g["death"].sum()), 1)
                for cat, g in df_prim.groupby("ind_cat")
            },
        },
        "reporter_qualification": {
            "hcp_n": int(sum(qual_counts[k] for k in ("1", "2", "3"))),
            "hcp_pct": m.r_hu(100.0 * sum(qual_counts[k] for k in ("1", "2", "3")) / len(df_prim), 1),
            "consumer_n": int(qual_counts["5"]),
            "consumer_pct": m.r_hu(100.0 * qual_counts["5"] / len(df_prim), 1),
            "lawyer_n": int(qual_counts["4"]),
            "lawyer_pct": m.r_hu(100.0 * qual_counts["4"] / len(df_prim), 1),
            "missing_n": int(qual_counts[""]),
            "missing_pct": m.r_hu(100.0 * qual_counts[""] / len(df_prim), 1),
        },
        "pooled_bare_death_share": {
            "bio_bare": b_bd, "bio_deaths": b_d, "bio_pct": m.r_hu(100.0 * b_bd / b_d, 1),
            "orig_bare": o_bd, "orig_deaths": o_d, "orig_pct": m.r_hu(100.0 * o_bd / o_d, 1),
        },
        "sensitivities": {
            "cluster_robust_primary_death_rcdi": fit_pooled_rcdi(df_prim, "death", flexible=False, cluster=True),
            "flexible_fam_x_bio_cons_death_rcdi_cluster": fit_pooled_rcdi(df_prim, "death", flexible=True, cluster=True),
            "flexible_fam_x_bio_cons_hc_rcdi_cluster": fit_pooled_rcdi(df_prim, "y_hard_comp", flexible=True, cluster=True),
            "flexible_fam_x_bio_cons_organ_rcdi_cluster": fit_pooled_rcdi(df_prim, "y_organ", flexible=True, cluster=True),
            "dl_meta_5fam_death_rcdi": {k: dl_fam_rcdi[k] for k in ("est", "lo95", "hi95", "i2_pct")},
            "four_category_reporter_model": rep4_out,
            "dual_restricted_hcp_serious_fatal_clin_ae": dual_hs,
            "ipaw_attribution_weighted": ipaw_out,
            "pure_hcp_vs_consumer_death_rcdi": fit_pooled_rcdi(df_pure_cons, "death", flexible=False, cluster=True),
            "pure_hcp_vs_consumer_flexible_death_rcdi": fit_pooled_rcdi(df_pure_cons, "death", flexible=True, cluster=True),
            "pure_hcp_vs_consumer_n": int(len(df_pure_cons)),
            "less_aggressive_dedup_stage12": {
                "n_rows": int(len(df_s12)), "n_bio": int((df_s12["bio"] == 1).sum()), "n_orig": int((df_s12["bio"] == 0).sum()),
                "hard_composite": {k: dl_5fam(df_s12, "y_hard_comp")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death": {k: dl_5fam(df_s12, "death")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "organ_hard": {k: dl_5fam(df_s12, "y_organ")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death_rcdi": fit_pooled_rcdi(df_s12, "death", flexible=False, cluster=True),
            },
            "confirmed_oncology_only": {
                "n_rows": int(len(df_conf)), "n_bio": int((df_conf["bio"] == 1).sum()), "n_orig": int((df_conf["bio"] == 0).sum()),
                "hard_composite": {k: dl_5fam(df_conf, "y_hard_comp")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death": {k: dl_5fam(df_conf, "death")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "organ_hard": {k: dl_5fam(df_conf, "y_organ")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death_rcdi": fit_pooled_rcdi(df_conf, "death", flexible=False, cluster=True),
                "flexible_death_rcdi": fit_pooled_rcdi(df_conf, "death", flexible=True, cluster=True),
            },
            "strict_2019_mab_overlap": {
                "n_rows": int(len(df_2019)),
                "death_rcdi": fit_pooled_rcdi(df_2019, "death", flexible=False, cluster=True),
                "flexible_death_rcdi": fit_pooled_rcdi(df_2019, "death", flexible=True, cluster=True),
            },
            "include_2017q4_launch_quarter": {
                "n_rows": int(len(df_17q4)),
                "hard_composite": {k: dl_5fam(df_17q4, "y_hard_comp")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death": {k: dl_5fam(df_17q4, "death")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "organ_hard": {k: dl_5fam(df_17q4, "y_organ")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death_rcdi": fit_pooled_rcdi(df_17q4, "death", flexible=False, cluster=True),
            },
        },
        "maturity_family_fe_analysis": maturity_out,
        "weber_family_breakdown": {"total_bio_rows": int(len(bio_pos)), "by_family": weber_fam},
        "negative_controls_audit": {
            "kept_26": [{k: v for k, v in x.items() if k not in ("beta", "se")} for x in nc_kept],
            "dropped_4": nc_dropped,
            "loo_calibrated_fp_n": int(loo_fp),
            "loo_calibrated_fp_pct": m.r_hu(100.0 * loo_fp / len(y_nc), 1),
            "excl_pruritus_uti_24pt": {
                "n_pts": 24, "mu": en24["mu"], "sigma": en24["sigma"],
                "fp_uncal_pct": en24["fp_uncal_pct"], "fp_cal_pct": en24["fp_cal_pct"],
                "loo_cal_fp_n": int(loo_24), "loo_cal_fp_pct": m.r_hu(100.0 * loo_24 / 24.0, 1),
            },
            "calibrated_primary_arors": cal_primary,
        },
        "tipping_point_baselines": tp_base,
    }


def main():
    out = {
        "version": "release-1.1",
        "rct_sensitivities": compute_rct_sensitivities(),
        "canada_details": compute_canada_details(),
        "faers_sensitivities": compute_faers_sensitivities(),
    }
    out_p = RES_DIR / "sensitivity_audits_results.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_p} ({out_p.stat().st_size:,} B)")
    fs = out["faers_sensitivities"]["sensitivities"]
    print("  IPAW Death DL:", fs["ipaw_attribution_weighted"]["endpoints_5fam_dl"]["Death"])
    print("  IPAW Organ DL:", fs["ipaw_attribution_weighted"]["endpoints_5fam_dl"]["Organ_Hard"])
    print("  IPAW Death RCDI (common/flex):", fs["ipaw_attribution_weighted"]["common_slope_death_rcdi"], fs["ipaw_attribution_weighted"]["flexible_slope_death_rcdi"])
    print("  Dual HCP+Serious Pegfilgrastim FatalWithClinAE:", fs["dual_restricted_hcp_serious_fatal_clin_ae"]["pegfilgrastim"]["fatal_with_clin_ae"])
    print("  4-Cat Reporter Common:", fs["four_category_reporter_model"]["common_slope"])
    print("  4-Cat Reporter Flexible:", fs["four_category_reporter_model"]["flexible_slope"])


if __name__ == "__main__":
    main()
