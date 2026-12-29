#!/usr/bin/env python3
import os
"""
External Regulatory (EMA EPAR, Drugs@FDA), ClinicalTrials.gov v2, and Health Canada Vigilance Extraction:
  1. EMA Official EPAR Medicines JSON (all European biosimilar authorizations across 5 families)
  2. FDA Drugs@FDA Biologics (BLA 351(k) biosimilars + reference BLAs across 5 families)
  3. ClinicalTrials.gov API v2 biosimilar trials across 5 families (metadata + Phase III RCT results arms)
  4. Autonomous Health Canada Vigilance 5-family extraction (2015-2026; originators, biosimilars, INN)
  5. Live openFDA FAERS count probe across all 5 families (biosimilars, originators, unattributed INN)
"""
import csv
import gzip
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote_plus

import requests

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
VAL_DIR = RAW_DIR / "validation"
VAL_DIR.mkdir(parents=True, exist_ok=True)
CV_RAW = Path(os.environ.get("CANADA_VIGILANCE_DIR", str(Path(__file__).resolve().parent.parent / "data" / "canada_vigilance")))

SESS = requests.Session()
SESS.headers.update({"User-Agent": "OncologyBiosimilarPV-Audit/1.0 (Academic Research)"})

FAMILIES = {
    "trastuzumab": {
        "originators": ["HERCEPTIN"],
        "biosimilars": [
            "OGIVRI", "TRASTUZUMAB-DKST", "HERZUMA", "TRASTUZUMAB-PKRB",
            "ONTRUZANT", "TRASTUZUMAB-DTTB", "TRAZIMERA", "TRASTUZUMAB-QYYP",
            "KANJINTI", "TRASTUZUMAB-ANNS", "HERCESSI", "TRASTUZUMAB-STRF",
            "ZERCUPRI", "TUZNUE", "TRASTUZUMAB-ZERC"
        ],
        "inn": "TRASTUZUMAB",
        "exclude_substrings": ["EMTANSINE", "DERUXTECAN", "KADCYLA", "ENHERTU", "PHESGO", "HYLECTA", "HYALURONIDASE", "PERTUZUMAB"],
    },
    "bevacizumab": {
        "originators": ["AVASTIN"],
        "biosimilars": [
            "MVASI", "BEVACIZUMAB-AWWB", "ZIRABEV", "BEVACIZUMAB-BVZR",
            "ALYMSYS", "BEVACIZUMAB-MALY", "VEGZELMA", "BEVACIZUMAB-ADCD",
            "AVZIVI", "JOBEVNE", "BEVACIZUMAB-TNJN", "BEVACIZUMAB-NWGD",
            "AYBINTIO", "ONBEVZI", "OYAVAS", "ABEVMY", "BAMBEVI", "EQUIDACENT"
        ],
        "inn": "BEVACIZUMAB",
        "exclude_substrings": [],
    },
    "rituximab": {
        "originators": ["RITUXAN", "MABTHERA"],
        "biosimilars": [
            "TRUXIMA", "RITUXIMAB-ABBS", "RUXIENCE", "RITUXIMAB-PVVR",
            "RIABNI", "RITUXIMAB-ARRX", "RIXATHON", "RIXIMYO", "BLITZIMA", "RITEMVIA", "RITUZENA"
        ],
        "inn": "RITUXIMAB",
        "exclude_substrings": ["HYCELA", "HYALURONIDASE"],
    },
    "pegfilgrastim": {
        "originators": ["NEULASTA"],
        "biosimilars": [
            "FULPHILA", "PEGFILGRASTIM-JMDB", "UDENYCA", "PEGFILGRASTIM-CBQV",
            "ZIEXTENZO", "PEGFILGRASTIM-BMEZ", "NYVEPRIA", "PEGFILGRASTIM-APGF",
            "FYLNETRA", "PEGFILGRASTIM-PBBK", "STIMUFEND", "PEGFILGRASTIM-FPGK",
            "PELGRAZ", "PELMEG", "CEGFILIM", "GRASUSTEK", "LAPELGA", "PEGBIONTA"
        ],
        "inn": "PEGFILGRASTIM",
        "exclude_substrings": [],
    },
    "filgrastim": {
        "originators": ["NEUPOGEN"],
        "biosimilars": [
            "ZARXIO", "ZARZIO", "FILGRASTIM-SNDZ", "NIVESTYM", "NIVESTIM", "FILGRASTIM-AAFI",
            "RELEUKO", "FILGRASTIM-AYOW", "NYPOZI", "FILGRASTIM-TXID",
            "GRASTOFIL", "ACCOFIL", "TEVAGRASTIM", "RATIOGRASTIM", "FILGRASTIM HEXAL", "GRANIX", "TBO-FILGRASTIM"
        ],
        "inn": "FILGRASTIM",
        "exclude_substrings": ["PEGFILGRASTIM", "LIPEGFILGRASTIM", "EFLAPEGRASTIM"],
    },
}

MEDERR_TERMS = {
    "off label use", "product use in unapproved indication", "product use issue",
    "product dose omission issue", "underdose", "intentional underdose",
    "accidental overdose", "incorrect dose administered", "inappropriate schedule of product administration",
    "drug administration error", "prescribing error", "dispensing error",
    "medication error", "wrong technique in product usage process",
    "incorrect route of product administration", "extra dose administered",
    "wrong product administered", "intercepted product dispensing error",
}


def fetch_json_retry(url, params=None, timeout=60, retries=3):
    for att in range(retries):
        try:
            r = SESS.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            time.sleep(1.5 * (att + 1))
        except Exception:
            time.sleep(2.0 * (att + 1))
    return None


def step1_ema_epar():
    print("[1/5] Fetching EMA official EPAR Medicines JSON...")
    url = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines_json-report_en.json"
    data = fetch_json_retry(url, timeout=90)
    if not data:
        print("  [WARN] EMA EPAR unavailable")
        return {}
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                data = v
                break
    matched = []
    for rec in data:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("category", "")).lower() != "human":
            continue
        blob = (str(rec.get("active_substance", "")) + " " + str(rec.get("international_non_proprietary_name_common_name", ""))).lower()
        for fk in FAMILIES:
            if fk == "filgrastim" and "pegfilgrastim" in blob:
                continue
            if fk in blob and not any(x.lower() in blob for x in ["emtansine", "deruxtecan", "hyaluronidase", "pertuzumab"]):
                is_bio = str(rec.get("biosimilar", "")).lower() == "yes"
                matched.append({
                    "family": fk,
                    "name": rec.get("name_of_medicine", ""),
                    "active_substance": rec.get("active_substance", ""),
                    "biosimilar": is_bio,
                    "status": rec.get("medicine_status", ""),
                    "auth_date": rec.get("marketing_authorisation_date", ""),
                    "mah": rec.get("marketing_authorisation_developer_applicant_holder", ""),
                    "ema_number": rec.get("ema_product_number", ""),
                })
                break
    out = {"total_ema_records": len(data), "matched_5families": matched,
           "n_biosimilars": sum(1 for x in matched if x["biosimilar"]),
           "by_family": {fk: {"bio": sum(1 for x in matched if x["family"] == fk and x["biosimilar"]),
                              "orig": sum(1 for x in matched if x["family"] == fk and not x["biosimilar"])} for fk in FAMILIES}}
    (VAL_DIR / "ema_epar_5families.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  EMA EPAR saved: {len(data)} total, {len(matched)} in 5 families ({out['n_biosimilars']} biosimilars) | {out['by_family']}")
    return out


def step2_fda_drugsfda_blas():
    print("[2/5] Fetching FDA Drugs@FDA BLA registry across 5 biologic families...")
    blas = []
    for fk, cfg in FAMILIES.items():
        terms = [cfg["inn"]] + cfg["originators"] + [b for b in cfg["biosimilars"] if "-" in b]
        seen_app = set()
        for q_term in [cfg["inn"]] + cfg["originators"]:
            url = f"https://api.fda.gov/drug/drugsfda.json?search=products.active_ingredients.name:\"{quote_plus(q_term)}\"&limit=100"
            d = fetch_json_retry(url, timeout=45)
            time.sleep(0.25)
            if not d or "results" not in d:
                continue
            for r in d["results"]:
                app_no = r.get("application_number", "")
                if not app_no.startswith("BLA") or app_no in seen_app:
                    continue
                prods = r.get("products", [])
                brand_names = sorted({p.get("brand_name", "") for p in prods if p.get("brand_name")})
                ai_names = sorted({a.get("name", "") for p in prods for a in p.get("active_ingredients", [])})
                blob = (" ".join(brand_names) + " " + " ".join(ai_names)).upper()
                if any(ex in blob for ex in cfg["exclude_substrings"]):
                    continue
                if fk == "filgrastim" and "PEGFILGRASTIM" in blob:
                    continue
                seen_app.add(app_no)
                # Orig approval date from submissions
                orig_dates = [s.get("submission_status_date", "") for s in r.get("submissions", []) if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP"]
                app_date = min(orig_dates) if orig_dates else ""
                is_orig = any(o in blob for o in cfg["originators"])
                blas.append({
                    "family": fk,
                    "application_number": app_no,
                    "sponsor": r.get("sponsor_name", ""),
                    "brands": brand_names,
                    "active_ingredients": ai_names,
                    "approval_date": app_date,
                    "is_originator": is_orig,
                    "marketing_status": sorted({p.get("marketing_status", "") for p in prods}),
                })
    out = {"total_blas": len(blas), "blas": sorted(blas, key=lambda x: (x["family"], not x["is_originator"], x["approval_date"])),
           "by_family": {fk: {"originator": sum(1 for b in blas if b["family"] == fk and b["is_originator"]),
                              "biosimilar": sum(1 for b in blas if b["family"] == fk and not b["is_originator"])} for fk in FAMILIES}}
    (VAL_DIR / "fda_drugsfda_blas_5families.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  FDA Drugs@FDA BLAs saved: {len(blas)} BLAs | {out['by_family']}")
    return out


def step3_ctgov_biosimilar_trials():
    print("[3/5] Fetching ClinicalTrials.gov v2 oncology biosimilar trials + Phase III results...")
    all_studies = {}
    phase3_results = []
    for fk in FAMILIES:
        token = None
        fam_n = 0
        while True:
            params = {
                "query.term": f"biosimilar AND {fk}",
                "pageSize": 100,
                "format": "json",
            }
            if token:
                params["pageToken"] = token
            d = fetch_json_retry("https://clinicaltrials.gov/api/v2/studies", params=params, timeout=60)
            time.sleep(0.25)
            if not d:
                break
            studies = d.get("studies", [])
            for st in studies:
                ps = st.get("protocolSection", {})
                nct = ps.get("identificationModule", {}).get("nctId", "")
                if not nct:
                    continue
                title = ps.get("identificationModule", {}).get("briefTitle", "")
                if fk == "filgrastim" and "pegfilgrastim" in title.lower() and "filgrastim" not in title.lower().replace("pegfilgrastim", ""):
                    continue
                phases = ps.get("designModule", {}).get("phases", [])
                status = ps.get("statusModule", {}).get("overallStatus", "")
                has_res = st.get("hasResults", False)
                enroll = ps.get("designModule", {}).get("enrollmentInfo", {}).get("count", 0)
                arms = [a.get("label", "") for a in ps.get("armsInterventionsModule", {}).get("armGroups", [])]
                conds = ps.get("conditionsModule", {}).get("conditions", [])
                if nct not in all_studies:
                    all_studies[nct] = {
                        "nct": nct, "family": fk, "title": title, "phases": phases,
                        "status": status, "has_results": has_res, "enrollment": enroll,
                        "conditions": conds[:4], "arms": arms[:6],
                    }
                    fam_n += 1
                    # Extract exact AE/SAE arm counts for Phase III trials with posted results!
                    if has_res and ("PHASE3" in phases or "PHASE2" in phases):
                        ae_mod = st.get("resultsSection", {}).get("adverseEventsModule", {})
                        eg = ae_mod.get("eventGroups", [])
                        if len(eg) >= 2:
                            # Also extract specific IRR / anaphylaxis / hypersensitivity / cardiotoxicity / neutropenia terms
                            serious_events = ae_mod.get("seriousEvents", [])
                            other_events = ae_mod.get("otherEvents", [])
                            phase3_results.append({
                                "nct": nct, "family": fk, "title": title, "phases": phases,
                                "conditions": conds[:3],
                                "event_groups": [
                                    {
                                        "id": g.get("id"), "title": g.get("title", ""), "desc": (g.get("description", "") or "")[:180],
                                        "serious_affected": g.get("seriousNumAffected", 0), "serious_at_risk": g.get("seriousNumAtRisk", 0),
                                        "other_affected": g.get("otherNumAffected", 0), "other_at_risk": g.get("otherNumAtRisk", 0),
                                        "deaths_affected": g.get("deathsNumAffected", 0), "deaths_at_risk": g.get("deathsNumAtRisk", 0),
                                    } for g in eg
                                ],
                                "n_serious_terms": len(serious_events),
                                "n_other_terms": len(other_events),
                            })
            token = d.get("nextPageToken")
            if not token:
                break
        print(f"  CT.gov {fk:14s}: {fam_n} trials")
    out = {
        "total_unique_trials": len(all_studies),
        "n_with_results": sum(1 for x in all_studies.values() if x["has_results"]),
        "n_phase3_with_ae_arms": len(phase3_results),
        "by_family": {fk: sum(1 for x in all_studies.values() if x["family"] == fk) for fk in FAMILIES},
        "trials_summary": list(all_studies.values()),
        "phase3_ae_results": phase3_results,
    }
    (VAL_DIR / "ctgov_biosimilar_trials_5families.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  CT.gov saved: {out['total_unique_trials']} unique trials ({out['n_with_results']} with results, {out['n_phase3_with_ae_arms']} Phase 2/3 AE arm tables)")
    return out


def step4_canada_vigilance():
    print("[4/5] Extracting 5-family oncology biologics from official Health Canada Vigilance (1,286,456 reports)...")
    # Build uppercase token matchers
    orig_map = {}
    bio_map = {}
    for fk, cfg in FAMILIES.items():
        for o in cfg["originators"]:
            orig_map[o] = fk
        for b in cfg["biosimilars"]:
            bio_map[b] = fk

    def classify_drug(name_u: str):
        # First reject ADCs / SC hyaluronidase combos
        for bad in ["EMTANSINE", "DERUXTECAN", "KADCYLA", "ENHERTU", "PHESGO", "HYLECTA", "HYCELA", "HYALURONIDASE"]:
            if bad in name_u:
                return None, None
        for b, fk in bio_map.items():
            if b in name_u:
                return fk, "biosimilar"
        for o, fk in orig_map.items():
            if o in name_u:
                return fk, "originator"
        # Check pure INN (check pegfilgrastim before filgrastim!)
        for fk in ["trastuzumab", "bevacizumab", "rituximab", "pegfilgrastim", "filgrastim"]:
            if fk.upper() in name_u:
                if fk == "filgrastim" and ("PEGFILGRASTIM" in name_u or "LIPEGFILGRASTIM" in name_u):
                    continue
                return fk, "unattributed_inn"
        return None, None

    # Pass 1: scan report_drug.txt
    rep_hits = defaultdict(list)  # report_id -> list of (fk, class, drugname, role)
    with open(CV_RAW / "report_drug.txt", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            cols = [c.strip('"') for c in line.rstrip("\r\n").split("$")]
            if len(cols) < 5:
                continue
            rid = cols[1]
            dname = cols[3].upper()
            role = cols[4].upper()
            fk, cls = classify_drug(dname)
            if fk:
                rep_hits[rid].append((fk, cls, dname, role))

    target_rids = set(rep_hits.keys())
    print(f"  Matched {len(target_rids):,} raw Canada Vigilance reports across 5 families")

    # Pass 2: read reports.txt for dates, serious, death, age, sex, reporter
    rep_meta = {}
    total_national = 0
    with open(CV_RAW / "reports.txt", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            total_national += 1
            cols = [c.strip('"') for c in line.rstrip("\r\n").split("$")]
            if len(cols) < 20:
                continue
            rid = cols[0]
            if rid not in target_rids:
                continue
            # Date received: cols[3] e.g. 24-FEB-22 or YYYY-MM-DD
            dt = cols[3] or cols[4]
            # Exact Health Canada Fatal outcome is strictly cols[17] == 'Fatal' (cols[32] is other-serious flag!)
            is_fatal = (len(cols) > 17 and cols[17].strip().upper() == "FATAL")
            rep_meta[rid] = {
                "report_id": rid,
                "date_received": dt,
                "date_initial": cols[4] if len(cols) > 4 else "",
                "serious": cols[26] if len(cols) > 26 else "",
                "death": "1" if is_fatal else "0",
                "sex": cols[10] if len(cols) > 10 else "",
                "age": cols[13] if len(cols) > 13 else "",
                "reporter_type": cols[34] if len(cols) > 34 else "",
                "source": cols[37] if len(cols) > 37 else "",
            }

    # Pass 3: reactions.txt
    rep_pts = defaultdict(list)
    with open(CV_RAW / "reactions.txt", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            cols = [c.strip('"') for c in line.rstrip("\r\n").split("$")]
            if len(cols) < 6:
                continue
            rid = cols[1]
            if rid in target_rids:
                pt = cols[5].strip()
                if pt:
                    rep_pts[rid].append(pt)

    # Pass 4: report_drug_indication.txt
    rep_inds = defaultdict(list)
    ind_p = CV_RAW / "report_drug_indication.txt"
    if ind_p.exists():
        with open(ind_p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                cols = [c.strip('"') for c in line.rstrip("\r\n").split("$")]
                if len(cols) < 5:
                    continue
                rid = cols[1]
                if rid in target_rids:
                    ind = cols[4].strip()
                    if ind:
                        rep_inds[rid].append(ind)

    # Parse year & build clean JSON.gz (2015-2026)
    def parse_year_quarter(dt_str):
        m = re.search(r"(\d{2})-([A-Z]{3})-(\d{2})", dt_str.upper())
        if m:
            mon_map = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
                       "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
            yy = int(m.group(3))
            yr = 2000 + yy if yy <= 30 else 1900 + yy
            mo = mon_map.get(m.group(2), 1)
            return yr, (mo - 1) // 3 + 1
        m2 = re.search(r"(19|20)(\d{2})[-/](\d{2})", dt_str)
        if m2:
            yr = int(m2.group(1) + m2.group(2))
            mo = int(m2.group(3))
            return yr, (mo - 1) // 3 + 1
        return 0, 0

    records = []
    excluded_mederr = 0
    for rid, meta in rep_meta.items():
        yr, qtr = parse_year_quarter(meta["date_received"])
        if yr < 2015 or yr > 2026:
            continue
        pts = sorted(set(rep_pts.get(rid, [])))
        pts_l = {p.lower() for p in pts}
        if pts_l & MEDERR_TERMS:
            excluded_mederr += 1
            continue
        hits = rep_hits[rid]
        # Prefer biosimilar > originator > unattributed_inn per family
        fam_assign = {}
        prio = {"biosimilar": 3, "originator": 2, "unattributed_inn": 1}
        for fk, cls, dn, rl in hits:
            if fk not in fam_assign or prio[cls] > prio[fam_assign[fk][0]]:
                fam_assign[fk] = (cls, dn)
        records.append({
            "report_id": rid,
            "year": yr,
            "quarter": qtr,
            "yq": f"{yr}-Q{qtr}",
            "date_received": meta["date_received"],
            "death": meta["death"],
            "serious": meta["serious"],
            "sex": meta["sex"],
            "age": meta["age"],
            "reporter_type": meta["reporter_type"],
            "families": {k: {"class": v[0], "drug": v[1]} for k, v in fam_assign.items()},
            "pts": pts,
            "indications": sorted(set(rep_inds.get(rid, []))),
        })

    out_obj = {
        "total_national_reports": total_national,
        "raw_5family_all_years": len(target_rids),
        "med_errors_excluded_2015_2026": excluded_mederr,
        "analytic_n_2015_2026": len(records),
        "records": records,
    }
    with gzip.open(VAL_DIR / "canada_vigilance_5families_2015_2026.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(out_obj, gz)
    cls_counts = Counter(v["class"] for r in records for v in r["families"].values())
    print(f"  Canada Vigilance saved: {len(records):,} curated 2015-2026 reports (-{excluded_mederr:,} MedErr) | {dict(cls_counts)}")
    return out_obj


def step5_probe_faers_counts():
    print("[5/5] Probing exact live openFDA FAERS counts (2015-Q1 to 2026-Q3)...")
    probe = {}
    for fk, cfg in FAMILIES.items():
        # Biosimilar brand/suffix union
        bio_q = " OR ".join(f'patient.drug.medicinalproduct:"{b}"' for b in cfg["biosimilars"])
        orig_q = " OR ".join(f'patient.drug.medicinalproduct:"{o}"' for o in cfg["originators"])
        inn_q = f'patient.drug.openfda.generic_name:"{cfg["inn"]}"'

        def get_cnt(q, start="20150101", end="20260930"):
            full = f"receivedate:[{start} TO {end}] AND ({q})"
            d = fetch_json_retry("https://api.fda.gov/drug/event.json", params={"search": full, "limit": 1}, timeout=45)
            time.sleep(0.25)
            return d["meta"]["results"]["total"] if d and "meta" in d else 0

        c_bio_15 = get_cnt(bio_q, "20150101", "20260930")
        c_orig_15 = get_cnt(orig_q, "20150101", "20260930")
        c_orig_19 = get_cnt(orig_q, "20190101", "20260930")
        c_inn_15 = get_cnt(inn_q, "20150101", "20260930")
        probe[fk] = {
            "biosimilar_2015_2026Q3": c_bio_15,
            "originator_2015_2026Q3": c_orig_15,
            "originator_2019_2026Q3": c_orig_19,
            "all_inn_2015_2026Q3": c_inn_15,
        }
        print(f"  FAERS {fk:14s}: bio(15-26)={c_bio_15:6,d} | orig(15-26)={c_orig_15:6,d} | orig(19-26)={c_orig_19:6,d} | all_inn={c_inn_15:7,d}")
    (VAL_DIR / "step0_faers_probe_counts.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    return probe


if __name__ == "__main__":
    step1_ema_epar()
    step2_fda_drugsfda_blas()
    step3_ctgov_biosimilar_trials()
    step4_canada_vigilance()
    step5_probe_faers_counts()
    print("[EXTERNAL REGULATORY & HEALTH CANADA EXTRACTION COMPLETE]")
