#!/usr/bin/env python3
"""
Article 55 (v4.1) — Deterministic Sensitivity & Primary-Data Verification Ledger
Computes and freezes all sensitivity-arbitration sensitivity and reconciliation numbers
directly from _WORK/01_raw_data/ and _WORK/03_results/master_results.json:
  - Mortality RCT baseline-risk stratification & RR vs ARD weighting share
  - Health Canada pegfilgrastim-specific bare-death counts & 2015-2017 vs 2023-2026 Hard Composite
  - Exact FAERS unit-conversion arithmetic (unique cases vs family-exposure rows)
  - Case-ID cluster-robust SEs & less-aggressive Stage-1/2 deduplication sensitivity
  - FAERS geographic composition, indication composition, confirmed-oncology & 2019+ mAb overlap sensitivities
  - Flexible family*bio + family*non-HCP interaction model, DL meta-analysis of 5 family NDIs, & pure HCP vs consumer sensitivity
  - Pooled 5-family FAERS bare-death share & Weber family breakdown
  - Exact 26 included / 4 excluded negative-control PTs & leave-one-out empirical null calibration
  - Tipping-point baseline contingency counts
  - Live-verified ClinicalTrials.gov v2 AE/mortality observation windows for all 21 RCTs
"""
import gzip
import importlib.util
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE_DIR = pathlib.Path(__file__).resolve().parents[2]
CODE_DIR = BASE_DIR / "_WORK" / "02_code"
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
RES_DIR = BASE_DIR / "_WORK" / "03_results"

spec = importlib.util.spec_from_file_location("m", CODE_DIR / "02_analyze_p09.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

mr = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))

# Compact ClinicalTrials.gov v2 verified observation windows for all 21 RCTs (fetched from CT.gov API v2)
CTGOV_WINDOWS = {
    "NCT03084237": "AE/SAE: to 30 d post-dose (<=14 mo); Mortality: <=36 mo",
    "NCT02187744": "SAE: to 6 mo post-dose (TEAE: to 50 d)",
    "NCT01989676": "AE/SAE/Death: to 70 d post-dose (max 328 wk)",
    "NCT01901146": "Neoadjuvant pre-switch: to 30 d post-dose (<=16 wk)",
    "NCT02472964": "AE/SAE: to 28 +/- 7 d post-dose (+ related SAE)",
    "NCT02149524": "Not listed in CT.gov AE header (primary endpoint 24 wk; 52 wk study)",
    "NCT01764022": "Up to 154 d",
    "NCT01966003": "19 wk",
    "NCT02364999": "55 wk",
    "NCT02754882": "ICF to end of treatment (~24 mo)",
    "NCT03296163": "Study completion (~24 mo)",
    "NCT01763645": "6 therapy cycles",
    "NCT03676192": "ICF to 28 d post-dose",
    "NCT01419665": "On-treatment + 30/90 d post-discontinuation (max 30 mo)",
    "NCT02213263": "Baseline to end of study (<=52 wk)",
    "NCT02747043": "Day 1 to 28 wk",
    "NCT02162771": "ICF to 30 d post-dose (median follow-up 39.9 mo)",
    "NCT02260804": "Overall study period (median follow-up 29.2 mo)",
    "NCT01735175": "6 mo post-last dose",
    "NCT01516736": "4 wk post-last dose",
    "NCT01519700": "Not listed in CT.gov AE header (continuous arms; 6 cycles)",
}


def compute_rct_mortality_sensitivities():
    trials = mr["ctgov_rcts"]["trials"]
    d15 = [t for t in trials if t["deaths_reported"]]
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
    strata = {}
    for key, cond in [
        ("high_risk_ge5pct", lambda t: (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) >= 0.05),
        ("low_risk_lt5pct", lambda t: (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) < 0.05),
        ("high_mort_ge10pct", lambda t: (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) >= 0.10),
        ("low_mort_lt10pct", lambda t: (t["bio_death"] + t["orig_death"]) / (t["bio_death_n"] + t["orig_death_n"]) < 0.10),
    ]:
        sub = [t for t in d15 if cond(t)]
        yi_rd, se_rd, yi_rr, se_rr = [], [], [], []
        for t in sub:
            da, dn1, dc, dn2 = t["bio_death"], t["bio_death_n"], t["orig_death"], t["orig_death_n"]
            r1, r2 = da / dn1, dc / dn2
            if da == 0 and dc == 0:
                r1c, r2c = 0.5 / (dn1 + 1.0), 0.5 / (dn2 + 1.0)
                se_d = math.sqrt(r1c * (1 - r1c) / (dn1 + 1.0) + r2c * (1 - r2c) / (dn2 + 1.0))
            else:
                se_d = math.sqrt(r1 * (1 - r1) / dn1 + r2 * (1 - r2) / dn2)
            yi_rd.append(r1 - r2)
            se_rd.append(se_d)
            if da + dc > 0:
                yi_rr.append(math.log(r1 / r2))
                se_rr.append(math.sqrt(1.0 / da - 1.0 / dn1 + 1.0 / dc - 1.0 / dn2))
        strata[key] = {
            "k_ard": len(sub),
            "k_rr": len(yi_rr),
            "n_patients": sum(t["bio_death_n"] + t["orig_death_n"] for t in sub),
            "n_deaths": sum(t["bio_death"] + t["orig_death"] for t in sub),
            "ard": m.reml_knha_meta(yi_rd, se_rd, "ard", -0.03, 0.03),
            "rr": m.reml_knha_meta(yi_rr, se_rr, "log_rr", math.log(0.80), math.log(1.25)),
        }
    return {
        "mortality_families": sorted({t["family"] for t in d15}),
        "top3_ncts": sorted(top3),
        "top3_deaths": sum(x[1] for x in w_ard if x[0] in top3),
        "total_deaths": sum(x[1] for x in w_ard),
        "top3_logrr_precision_pct": m.r_hu(100.0 * sum(x[2] for x in w_rr if x[0] in top3) / sum(x[2] for x in w_rr), 1),
        "top3_ard_precision_pct": m.r_hu(100.0 * sum(x[2] for x in w_ard if x[0] in top3) / sum(x[2] for x in w_ard), 1),
        "risk_strata": strata,
        "ctgov_windows": CTGOV_WINDOWS,
    }


def compute_canada_details():
    with gzip.open(RAW_DIR / "validation/canada_vigilance_5families_2015_2026.json.gz", "rt", encoding="utf-8") as gz:
        cv = json.load(gz)
    ca_peg = {"pre_2020q2": [0, 0, 0], "post_2020q2": [0, 0, 0], "conc_bio": [0, 0, 0], "conc_orig": [0, 0, 0]}
    ca_fam_conc = {fk: {"bio_d": 0, "bio_bare": 0, "orig_d": 0, "orig_bare": 0} for fk in m.FAMILIES}
    for r in cv["records"]:
        yr, qtr = r["year"], r["quarter"]
        if yr == 2026 and qtr > 2:
            continue
        yq = f"{yr}-Q{qtr}"
        pts_l = {p.lower() for p in r.get("pts") or []}
        inds_l = " ".join(r.get("indications") or [])
        if bool(m.NON_ONC_IND_RE.search(inds_l)) and not bool(m.ONC_IND_RE.search(inds_l)):
            continue
        is_death = 1 if str(r.get("death") or "").upper() in ("1", "Y", "YES") else 0
        is_bare = int(is_death == 1 and bool(pts_l) and all(pt in m.BARE_PSP_DEATH_PTS for pt in pts_l))
        for fk, finfo in r["families"].items():
            cls = finfo["class"]
            if cls == "unattributed_inn" and "GP2013" in (finfo.get("drug") or "").upper():
                cls = "biosimilar"
            if yr >= m.CONCURRENT_START_YEAR[fk]:
                if cls == "biosimilar":
                    ca_fam_conc[fk]["bio_d"] += is_death
                    ca_fam_conc[fk]["bio_bare"] += is_bare
                elif cls == "originator":
                    ca_fam_conc[fk]["orig_d"] += is_death
                    ca_fam_conc[fk]["orig_bare"] += is_bare
            if fk == "pegfilgrastim":
                kp = "post_2020q2" if yq >= "2020-Q2" else "pre_2020q2"
                ca_peg[kp][0] += 1
                ca_peg[kp][1] += is_death
                ca_peg[kp][2] += is_bare
                if yr >= 2018 and cls in ("biosimilar", "originator"):
                    kc = "conc_bio" if cls == "biosimilar" else "conc_orig"
                    ca_peg[kc][0] += 1
                    ca_peg[kc][1] += is_death
                    ca_peg[kc][2] += is_bare
    qrows = mr["canada_vigilance"]["descriptive_quarterly_series"]
    hc_1517 = [r["hard_rate_pct"] for r in qrows if r["year"] <= 2017]
    hc_2326 = [r["hard_rate_pct"] for r in qrows if r["year"] >= 2023]
    dth_2426 = [r["death_rate_pct"] for r in qrows if r["year"] >= 2024]
    return {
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
            ver = int(r.get("ver") or 1)
            rd = int(r.get("rd") or 0)
            prev = by_id.get(sid)
            if prev is None or ver > prev["_ver"] or (ver == prev["_ver"] and rd >= prev["_rd"]):
                r["_ver"] = ver
                r["_rd"] = rd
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
            co = (r.get("co") or "").upper()
            qual = str(r.get("qual") or "")
            hcp = 1 if qual in ("1", "2", "3") else 0
            death = 1 if str(r.get("dth") or "") == "1" else 0
            bare_psp = int(death == 1 and bool(pt_set) and all(pt in m.BARE_PSP_DEATH_PTS for pt in pt_set))
            y_anaph = int(bool(pt_set & m.ANAPH_IRR_PTS))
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
                    "id": r["id"], "family": fk, "bio": bio_flag, "ryear": ryear, "yr_c": ryear - 2021.0,
                    "concurrent": int(ryear >= m.CONCURRENT_START_YEAR[fk]), "onc_ok": int(not is_non_onc),
                    "ind_cat": ind_cat, "is_us": int(co == "US"), "co": co, "qual": qual, "hcp": hcp,
                    "age_ge65": int(age_y is not None and age_y >= 65.0), "age_miss": int(age_y is None),
                    "sex_female": int(str(r.get("sex") or "") == "2"),
                    "death": death, "bare_psp_death": bare_psp, "y_anaph": y_anaph,
                    "y_organ": y_org, "y_hard_comp": y_hc, "yrs_since_launch": yrs_l,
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

    def fit_pooled_ndi(df_in, yc, flexible=False, cluster=False):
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
            "ndi": m.r_hu(math.exp(b), 2),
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
                yi.append(r_f["beta"])
                sei.append(r_f["se"])
        return m.dl_random_effects(yi, sei)

    # DL of 5 family-specific Death NDIs
    yi_ndi, se_ndi = [], []
    for fk in m.FAMILIES:
        rn, _ = m.fit_nocebo_interaction(df_prim[df_prim["family"] == fk], "death")
        yi_ndi.append(rn["beta_int"])
        se_ndi.append(rn["se_int"])
    dl_fam_ndi = m.dl_random_effects(yi_ndi, se_ndi)

    # Confirmed oncology & 2019+ mAb overlap & pure HCP vs consumer
    df_conf = df_prim[df_prim["ind_cat"].isin(["confirmed_onc", "mixed_onc_non"])].copy()
    us_comm = {"trastuzumab": 2019, "bevacizumab": 2019, "rituximab": 2019, "pegfilgrastim": 2018, "filgrastim": 2015}
    df_2019 = df_prim[df_prim.apply(lambda r: r["ryear"] >= us_comm[r["family"]], axis=1)].copy()
    df_pure_cons = df_prim[df_prim["qual"].isin(["1", "2", "3", "5"])].copy()

    # Negative controls kept/dropped + LOO calibration
    nc_kept, nc_dropped = [], []
    for i, pt in enumerate(m.NEG_CTRL_30_PTS):
        res_nc, _ = m.fit_tost_glm(df_prim, f"nc_{i}", return_df_for_r=False, include_family_fe=True)
        if res_nc and res_nc["se"] < 1.2:
            nc_kept.append({"pt": pt, "aor": res_nc["aor"], "lo95": res_nc["lo95"], "hi95": res_nc["hi95"], "p": round(res_nc["p_two"], 4)})
        else:
            nc_dropped.append(pt)
    y_nc = np.array(mr["empirical_null_30pt"]["log_ors"])
    s_nc = np.array(mr["empirical_null_30pt"]["ses"])
    loo_fp = 0
    for j in range(len(y_nc)):
        mask = np.arange(len(y_nc)) != j
        en_j = m.fit_empirical_null(y_nc[mask], s_nc[mask])
        p_loo = 2.0 * stats.norm.sf(abs(y_nc[j] - en_j["mu_exact"]) / math.sqrt(s_nc[j] ** 2 + en_j["sigma_exact"] ** 2))
        if p_loo < 0.05:
            loo_fp += 1

    # Pooled bare-death share & Weber family breakdown
    b_d = int(df_prim.loc[df_prim["bio"] == 1, "death"].sum())
    b_bd = int(df_prim.loc[df_prim["bio"] == 1, "bare_psp_death"].sum())
    o_d = int(df_prim.loc[df_prim["bio"] == 0, "death"].sum())
    o_bd = int(df_prim.loc[df_prim["bio"] == 0, "bare_psp_death"].sum())

    bio_only = df_prim[(df_prim["bio"] == 1) & (df_prim["yrs_since_launch"] >= 0)]
    weber_fam = {}
    for fk in m.FAMILIES:
        s1 = bio_only[(bio_only["family"] == fk) & (bio_only["yrs_since_launch"] == 0)]
        s6 = bio_only[(bio_only["family"] == fk) & (bio_only["yrs_since_launch"] >= 5)]
        weber_fam[fk] = {
            "total_n": int((bio_only["family"] == fk).sum()),
            "yr1_n": int(len(s1)),
            "yr1_anaph": int(s1["y_anaph"].sum()),
            "yr1_anaph_pct": m.r_hu(100.0 * s1["y_anaph"].mean(), 1) if len(s1) else 0.0,
            "yr6p_n": int(len(s6)),
            "yr6p_anaph": int(s6["y_anaph"].sum()),
            "yr6p_anaph_pct": m.r_hu(100.0 * s6["y_anaph"].mean(), 1) if len(s6) else 0.0,
        }

    # Tipping point baseline counts
    census = json.loads((RAW_DIR / "validation/faers_inn_traceability_census_2015_2026Q3.json").read_text(encoding="utf-8"))
    tp_base = {}
    for fk in m.FAMILIES:
        sub = df_prim[df_prim["family"] == fk]
        nb, no = int((sub["bio"] == 1).sum()), int((sub["bio"] == 0).sum())
        eb, eo = int(sub.loc[sub["bio"] == 1, "death"].sum()), int(sub.loc[sub["bio"] == 0, "death"].sum())
        c = census[fk]
        unatt = c["all_total"] - sum(c["by_year_brand"].values())
        u_rate = max(0.01, min(0.50, (c["all_death"] - eb - eo) / max(1, unatt)))
        tp_base[fk] = {"nb": nb, "eb": eb, "no": no, "eo": eo, "unatt": unatt, "u_rate_pct": m.r_hu(100.0 * u_rate, 1)}

    ind_counts = Counter(df_prim["ind_cat"])
    qual_counts = Counter(df_prim["qual"])
    return {
        "exact_flow": {
            "raw": raw_pulled,
            "stage1": len(by_id),
            "out_of_window": n_out_win,
            "exact_composite_dups": n_exact,
            "xm_demo_dups": n_xm_demo,
            "xm_start_dups": n_xm_start,
            "stage23_total_dups": n_exact + n_xm_demo + n_xm_start,
            **flow_meta,
            "all_ind_rows": int(len(df_all)),
            "all_ind_unique_cases": int(df_all["id"].nunique()),
            "all_yr_onc_rows": int((df_all["onc_ok"] == 1).sum()),
            "all_yr_onc_unique_cases": int(df_all.loc[df_all["onc_ok"] == 1, "id"].nunique()),
            "primary_rows": int(len(df_prim)),
            "primary_unique_cases": int(df_prim["id"].nunique()),
            "primary_multifam_extra_rows": int(len(df_prim) - df_prim["id"].nunique()),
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
            "cluster_robust_primary_death_ndi": fit_pooled_ndi(df_prim, "death", flexible=False, cluster=True),
            "flexible_fam_x_bio_cons_death_ndi_cluster": fit_pooled_ndi(df_prim, "death", flexible=True, cluster=True),
            "flexible_fam_x_bio_cons_hc_ndi_cluster": fit_pooled_ndi(df_prim, "y_hard_comp", flexible=True, cluster=True),
            "flexible_fam_x_bio_cons_organ_ndi_cluster": fit_pooled_ndi(df_prim, "y_organ", flexible=True, cluster=True),
            "dl_meta_5fam_death_ndi": {k: dl_fam_ndi[k] for k in ("est", "lo95", "hi95", "i2_pct")},
            "pure_hcp_vs_consumer_death_ndi": fit_pooled_ndi(df_pure_cons, "death", flexible=False, cluster=True),
            "pure_hcp_vs_consumer_flexible_death_ndi": fit_pooled_ndi(df_pure_cons, "death", flexible=True, cluster=True),
            "pure_hcp_vs_consumer_n": int(len(df_pure_cons)),
            "less_aggressive_dedup_stage12": {
                "n_rows": int(len(df_s12)), "n_bio": int((df_s12["bio"] == 1).sum()), "n_orig": int((df_s12["bio"] == 0).sum()),
                "hard_composite": {k: dl_5fam(df_s12, "y_hard_comp")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death": {k: dl_5fam(df_s12, "death")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "organ_hard": {k: dl_5fam(df_s12, "y_organ")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death_ndi": fit_pooled_ndi(df_s12, "death", flexible=False, cluster=True),
            },
            "confirmed_oncology_only": {
                "n_rows": int(len(df_conf)), "n_bio": int((df_conf["bio"] == 1).sum()), "n_orig": int((df_conf["bio"] == 0).sum()),
                "hard_composite": {k: dl_5fam(df_conf, "y_hard_comp")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death": {k: dl_5fam(df_conf, "death")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "organ_hard": {k: dl_5fam(df_conf, "y_organ")[k] for k in ("est", "lo95", "hi95", "i2_pct")},
                "death_ndi": fit_pooled_ndi(df_conf, "death", flexible=False, cluster=True),
                "flexible_death_ndi": fit_pooled_ndi(df_conf, "death", flexible=True, cluster=True),
            },
            "strict_2019_mab_overlap": {
                "n_rows": int(len(df_2019)),
                "death_ndi": fit_pooled_ndi(df_2019, "death", flexible=False, cluster=True),
                "flexible_death_ndi": fit_pooled_ndi(df_2019, "death", flexible=True, cluster=True),
            },
        },
        "weber_family_breakdown": {"total_bio_rows": int(len(bio_only)), "by_family": weber_fam},
        "negative_controls_audit": {
            "kept_26": nc_kept,
            "dropped_4": nc_dropped,
            "loo_calibrated_fp_n": int(loo_fp),
            "loo_calibrated_fp_pct": m.r_hu(100.0 * loo_fp / len(y_nc), 1),
        },
        "tipping_point_baselines": tp_base,
    }


def main():
    out = {
        "version": "v4.1_astra_arbitration",
        "rct_mortality_sensitivities": compute_rct_mortality_sensitivities(),
        "canada_details": compute_canada_details(),
        "faers_sensitivities": compute_faers_sensitivities(),
    }
    out_p = RES_DIR / "arbitration_sensitivities_v41.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p} ({out_p.stat().st_size:,} B)")
    s = out["faers_sensitivities"]["sensitivities"]
    print("  Confirmed-onc flexible Death NDI:", s["confirmed_oncology_only"]["flexible_death_ndi"])
    print("  Pure HCP vs Consumer flexible Death NDI:", s["pure_hcp_vs_consumer_flexible_death_ndi"])
    print("  Strict 2019+ flexible Death NDI:", s["strict_2019_mab_overlap"]["flexible_death_ndi"])


if __name__ == "__main__":
    main()
