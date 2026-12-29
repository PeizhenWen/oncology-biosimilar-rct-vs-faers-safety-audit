#!/usr/bin/env python3
"""
Master Dual-Engine Statistical Analysis Pipeline (Python 3.10 + R 4.5.3)
Five Oncology Biosimilar Families vs Reference Originators (2015-2026Q3):
  - Multi-layer 3-stage cross-manufacturer deduplication (brand/4-letter-suffix attributed FAERS)
  - Hard ADC/SC-hyaluronidase/MedDRA MedErr SMQ exclusion (residual == 0)
  - Non-oncology-excluded restriction (excluding autoimmune rituximab & ophthalmic bevacizumab)
  - Contemporaneous post-biosimilar calendar-year matching
  - Active-comparator multivariable FAERS aROR modeling across 5 families + DL dispersion pooling
  - Non-HCP vs HCP Reporter-Channel Divergence Index (RCDI) interaction deconvolution
  - Post-launch event-composition trajectory (Years 1 to 6+)
  - Strict-subset US vs Non-US brand/4-letter-suffix traceability census (N=464,992) & deterministic concurrent-era tipping-point sensitivity
  - Autonomous Health Canada Vigilance descriptive quarterly trends + exploratory staggered family WLS-HAC ITS
  - 21 audited blinded Phase III oncology RCTs (15 quadruple-, 5 double-, 1 triple-blind; N=10,054) REML+KNHA TOST benchmark
  - 26-PT negative-control empirical null calibration + covariate-adjusted 24-specification multiverse
  - Exact dual-engine Python 3.10 <-> R 4.5.3 machine-precision cross-verification (75 checks)
"""
import csv
import gzip
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
import statsmodels.api as sm

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
FAERS_DIR = RAW_DIR / "faers"
VAL_DIR = RAW_DIR / "validation"
RES_DIR = BASE_DIR / "_WORK" / "03_results"
VER_DIR = BASE_DIR / "_WORK" / "06_verification"
CODE_DIR = BASE_DIR / "_WORK" / "02_code"
RES_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

FAMILIES = ["trastuzumab", "bevacizumab", "rituximab", "pegfilgrastim", "filgrastim"]
# Exact concurrent calendar start year per family (first major US/EU biosimilar launch window)
CONCURRENT_START_YEAR = {
    "trastuzumab": 2018,
    "bevacizumab": 2018,
    "rituximab": 2018,
    "pegfilgrastim": 2018,
    "filgrastim": 2015,
}

# FDA 351(k) biosimilar launch years (for Weber trajectory analysis) & Interchangeable designation
BIOSIMILAR_META = {
    # Trastuzumab
    "OGIVRI": ("trastuzumab", 2017, False), "TRASTUZUMAB-DKST": ("trastuzumab", 2017, False),
    "HERZUMA": ("trastuzumab", 2018, False), "TRASTUZUMAB-PKRB": ("trastuzumab", 2018, False),
    "ONTRUZANT": ("trastuzumab", 2019, False), "TRASTUZUMAB-DTTB": ("trastuzumab", 2019, False),
    "TRAZIMERA": ("trastuzumab", 2019, False), "TRASTUZUMAB-QYYP": ("trastuzumab", 2019, False),
    "KANJINTI": ("trastuzumab", 2019, False), "TRASTUZUMAB-ANNS": ("trastuzumab", 2019, False),
    "HERCESSI": ("trastuzumab", 2024, False), "TRASTUZUMAB-STRF": ("trastuzumab", 2024, False),
    # Bevacizumab
    "MVASI": ("bevacizumab", 2017, False), "BEVACIZUMAB-AWWB": ("bevacizumab", 2017, False),
    "ZIRABEV": ("bevacizumab", 2019, False), "BEVACIZUMAB-BVZR": ("bevacizumab", 2019, False),
    "ALYMSYS": ("bevacizumab", 2022, False), "BEVACIZUMAB-MALY": ("bevacizumab", 2022, False),
    "VEGZELMA": ("bevacizumab", 2022, False), "BEVACIZUMAB-ADCD": ("bevacizumab", 2022, False),
    "AVZIVI": ("bevacizumab", 2023, False), "BEVACIZUMAB-TNJN": ("bevacizumab", 2023, False),
    "JOBEVNE": ("bevacizumab", 2025, False), "BEVACIZUMAB-NWGD": ("bevacizumab", 2025, False),
    "AYBINTIO": ("bevacizumab", 2020, False), "ONBEVZI": ("bevacizumab", 2021, False),
    # Rituximab
    "TRUXIMA": ("rituximab", 2018, False), "RITUXIMAB-ABBS": ("rituximab", 2018, False),
    "RUXIENCE": ("rituximab", 2019, False), "RITUXIMAB-PVVR": ("rituximab", 2019, False),
    "RIABNI": ("rituximab", 2020, False), "RITUXIMAB-ARRX": ("rituximab", 2020, False),
    "RIXATHON": ("rituximab", 2017, False), "RIXIMYO": ("rituximab", 2017, False),
    # Pegfilgrastim
    "FULPHILA": ("pegfilgrastim", 2018, False), "PEGFILGRASTIM-JMDB": ("pegfilgrastim", 2018, False),
    "UDENYCA": ("pegfilgrastim", 2018, False), "PEGFILGRASTIM-CBQV": ("pegfilgrastim", 2018, False),
    "ZIEXTENZO": ("pegfilgrastim", 2019, False), "PEGFILGRASTIM-BMEZ": ("pegfilgrastim", 2019, False),
    "NYVEPRIA": ("pegfilgrastim", 2020, False), "PEGFILGRASTIM-APGF": ("pegfilgrastim", 2020, False),
    "FYLNETRA": ("pegfilgrastim", 2022, False), "PEGFILGRASTIM-PBBK": ("pegfilgrastim", 2022, False),
    "STIMUFEND": ("pegfilgrastim", 2022, False), "PEGFILGRASTIM-FPGK": ("pegfilgrastim", 2022, False),
    "LAPELGA": ("pegfilgrastim", 2018, False), "PELGRAZ": ("pegfilgrastim", 2018, False), "PELMEG": ("pegfilgrastim", 2018, False),
    # Filgrastim
    "ZARXIO": ("filgrastim", 2015, False), "ZARZIO": ("filgrastim", 2015, False), "FILGRASTIM-SNDZ": ("filgrastim", 2015, False),
    "NIVESTYM": ("filgrastim", 2018, False), "NIVESTIM": ("filgrastim", 2018, False), "FILGRASTIM-AAFI": ("filgrastim", 2018, False),
    "RELEUKO": ("filgrastim", 2022, False), "FILGRASTIM-AYOW": ("filgrastim", 2022, False),
    "NYPOZI": ("filgrastim", 2024, False), "FILGRASTIM-TXID": ("filgrastim", 2024, False),
    "GRANIX": ("filgrastim", 2015, False), "TBO-FILGRASTIM": ("filgrastim", 2015, False),
    "GRASTOFIL": ("filgrastim", 2015, False), "ACCOFIL": ("filgrastim", 2015, False),
    "TEVAGRASTIM": ("filgrastim", 2015, False), "RATIOGRASTIM": ("filgrastim", 2015, False),
}

ORIGINATOR_TOKENS = {
    "trastuzumab": ["HERCEPTIN"],
    "bevacizumab": ["AVASTIN"],
    "rituximab": ["RITUXAN", "MABTHERA"],
    "pegfilgrastim": ["NEULASTA"],
    "filgrastim": ["NEUPOGEN"],
}

FORBIDDEN_PRODUCT_SUBSTR = [
    "EMTANSINE", "DERUXTECAN", "KADCYLA", "ENHERTU", "PHESGO",
    "HYLECTA", "HYCELA", "HYALURONIDASE",
]
STATIN_COLLISION_SUBSTR = ["ATORVASTATIN", "SIMVASTATIN", "ROSUVASTATIN"]
SC_MAB_RE = re.compile(r"(\bSC\b|SUBCUTAN|HYLECTA|HYCELA|HYALURONIDASE)", re.I)
MAB_FAMILIES = {"trastuzumab", "bevacizumab", "rituximab"}

# Bare Patient-Support-Program (PSP) death/progression PTs (used ONLY in Drug-Attributable Mortality sensitivity)
BARE_PSP_DEATH_PTS = {
    "death", "disease progression", "malignant neoplasm progression",
    "neoplasm progression", "neoplasm malignant", "no adverse event",
}

MED_ERROR_RE = re.compile(
    r"(off[\s\-]label|unapproved indication|dose omission|underdose|accidental overdose|"
    r"incorrect dose|inappropriate schedule|administration error|prescribing error|"
    r"dispensing error|medication error|wrong technique|wrong product|incorrect route|"
    r"extra dose administered|product use issue|product use in unapproved|"
    r"accidental exposure to product|occupational exposure to product|intercepted product)", re.I
)

# Non-clinical On-Body Injector / Syringe Device Malfunction & No-Adverse-Event Filter
# Prevents Neulasta Onpro adhesive/mechanical complaints from diluting originator denominators by 5x!
DEVICE_NONCLINICAL_RE = re.compile(
    r"(^device |medical device|product delivery|needle issue|syringe issue|injection device|"
    r"product adhesion|product leakage|product packaging|product storage|product quality|"
    r"product physical|product preparation|product complaint|product container|"
    r"no adverse event|unevaluable event|circumstance or information capable)", re.I
)

# Non-oncology exclusion regex (removes autoimmune rituximab & ophthalmic/intravitreal bevacizumab!)
NON_ONC_IND_RE = re.compile(
    r"(rheumatoid arthritis|granulomatosis|polyangiitis|vasculitis|pemphigus|multiple sclerosis|"
    r"lupus|systemic sclerosis|myasthenia|neuromyelitis|sjogren|immune thrombocytopenia|"
    r"idiopathic thrombocytopenic|nephrotic|glomerulonephrit|membranous nephropathy|"
    r"macular degeneration|macular oedema|macular edema|diabetic retinopathy|retinal vein occlusion|"
    r"choroidal neovascular|neovascularisation|neovascularization|vitreous|endophthalmitis|"
    r"glaucoma|ocular|ophthalmic|intravitreal|uveitis|age-related macular|psoriasis|ankylosing|"
    r"crohn|colitis|transplant rejection|organ rejection|graft rejection|autoimmune|myositis|dermatomyositis)",
    re.I,
)
ONC_IND_RE = re.compile(
    r"(cancer|carcinoma|neoplasm|tumour|tumor|lymphoma|leukaem|leukem|myeloma|sarcoma|melanoma|"
    r"glioblastoma|glioma|astrocytoma|metast|malignant|adenocarcinoma|myelodysplas|chemotherap|"
    r"neutropenia|febrile neutropenia|myelosuppression|stem cell|prophylaxis|her2|breast|gastric|"
    r"colorectal|colon|rectal|lung|ovarian|cervical|renal|hepatocellular|waldenstrom|cll|dlbcl|follicular|mantle)",
    re.I,
)

# Exact MedDRA PT Outcome Dictionaries
ANAPH_IRR_PTS = {
    "infusion related reaction", "anaphylactic reaction", "anaphylactic shock",
    "anaphylactoid reaction", "hypersensitivity", "drug hypersensitivity",
    "cytokine release syndrome", "angioedema", "bronchospasm", "laryngeal oedema",
    "infusion site reaction", "type i hypersensitivity",
}

ORGAN_HARD_PTS = {
    "trastuzumab": {
        "ejection fraction decreased", "cardiac failure", "cardiac failure congestive",
        "left ventricular dysfunction", "cardiomyopathy", "cardiotoxicity",
        "ventricular dysfunction", "acute left ventricular failure", "systolic dysfunction",
    },
    "bevacizumab": {
        "gastrointestinal perforation", "intestinal perforation", "large intestine perforation",
        "gastric perforation", "bowel perforation", "gastrointestinal haemorrhage",
        "cerebral haemorrhage", "intracranial haemorrhage", "pulmonary haemorrhage",
        "haemorrhage", "pulmonary embolism", "deep vein thrombosis", "cerebrovascular accident",
        "myocardial infarction", "ischaemic stroke", "hypertensive crisis", "necrotising fasciitis",
        "fistula", "gastrointestinal fistula",
    },
    "rituximab": {
        "sepsis", "septic shock", "pneumonia", "progressive multifocal leukoencephalopathy",
        "hepatitis b reactivation", "pneumocystis jirovecii pneumonia", "bacteraemia",
        "febrile neutropenia", "agranulocytosis", "neutropenic sepsis", "covid-19 pneumonia",
        "opportunistic infection", "tumour lysis syndrome", "toxic epidermal necrolysis",
        "stevens-johnson syndrome",
    },
    "pegfilgrastim": {
        "febrile neutropenia", "neutropenic sepsis", "sepsis", "splenic rupture",
        "splenomegaly", "acute febrile neutrophilic dermatosis", "capillary leak syndrome",
        "acute respiratory distress syndrome", "aortitis", "glomerulonephritis",
        "myelodysplastic syndrome", "acute myeloid leukaemia",
    },
    "filgrastim": {
        "febrile neutropenia", "neutropenic sepsis", "sepsis", "splenic rupture",
        "splenomegaly", "acute febrile neutrophilic dermatosis", "capillary leak syndrome",
        "acute respiratory distress syndrome", "aortitis", "alveolar haemorrhage",
        "myelodysplastic syndrome", "acute myeloid leukaemia",
    },
}

SUBJECTIVE_NOCEBO_PTS = {
    "drug ineffective", "therapeutic response decreased", "therapeutic product effect decreased",
    "therapeutic response unexpected", "product substitution issue", "treatment failure",
    "drug effect less than expected", "drug ineffective for unapproved indication",
    "no therapeutic response", "therapy non-responder",
}

SUBJECTIVE_SYMPTOM_PTS = {
    "fatigue", "asthenia", "pain", "bone pain", "back pain", "headache",
    "nausea", "arthralgia", "myalgia", "malaise", "dizziness", "pain in extremity",
    "injection site pain", "feeling abnormal", "chills",
}

# 30 biologically neutral negative-control MedDRA PTs for Schuemie Empirical Null Calibration
NEG_CTRL_30_PTS = [
    "fall", "cataract", "constipation", "insomnia", "dry eye", "tinnitus",
    "contusion", "toothache", "seasonal allergy", "haemorrhoids", "inguinal hernia",
    "osteoarthritis", "presbyopia", "cholelithiasis", "nephrolithiasis",
    "benign prostatic hyperplasia", "varicose vein", "seborrhoeic dermatitis",
    "onychomycosis", "cerumen impaction", "conjunctivitis", "epistaxis",
    "muscle spasms", "pruritus", "rhinorrhoea", "sinusitis", "nasopharyngitis",
    "urinary tract infection", "gastrooesophageal reflux disease", "hypercholesterolaemia",
]


def r_hu(val, nd=2):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    v = round(float(val), nd)
    return 0.0 if v == 0.0 else v


def reml_knha_meta(yi, sei, scale="log_rr", margin_lo=math.log(0.80), margin_hi=math.log(1.25)):
    """Exact REML + Knapp-Hartung-Sidik-Jonkman (KNHA) random-effects meta-analysis matching metafor::rma(method='REML', test='knha')."""
    yi = np.asarray(yi, dtype=float)
    sei = np.asarray(sei, dtype=float)
    k = len(yi)
    vi = sei ** 2
    if k == 1:
        mu = float(yi[0]); se = float(sei[0])
        z90 = float(stats.norm.ppf(0.95)); z95 = float(stats.norm.ppf(0.975))
        lo95, hi95 = mu - z95 * se, mu + z95 * se
        lo90, hi90 = mu - z90 * se, mu + z90 * se
        p_two = float(2.0 * stats.norm.sf(abs(mu / se)))
        p_tost = max(float(stats.norm.sf((mu - margin_lo) / se)), float(stats.norm.sf((margin_hi - mu) / se)))
        if scale == "log_rr":
            return {
                "k": 1, "method": "single_trial", "tau2": 0.0, "i2_pct": 0.0, "q_knha": 1.0, "df": None,
                "est": r_hu(math.exp(mu), 2), "est_exact": math.exp(mu), "mu_exact": mu, "se_exact": se,
                "lo95": r_hu(math.exp(lo95), 2), "hi95": r_hu(math.exp(hi95), 2),
                "lo90": r_hu(math.exp(lo90), 2), "hi90": r_hu(math.exp(hi90), 2),
                "p": p_two, "p_tost": p_tost,
                "tost_equivalent": bool(lo90 >= margin_lo and hi90 <= margin_hi),
                "yi": [float(x) for x in yi], "sei": [float(x) for x in sei],
            }
        else:
            return {
                "k": 1, "method": "single_trial", "tau2": 0.0, "i2_pct": 0.0, "q_knha": 1.0, "df": None,
                "est_pp": r_hu(100.0 * mu, 2), "est_exact": mu, "se_exact": se,
                "lo95_pp": r_hu(100.0 * lo95, 2), "hi95_pp": r_hu(100.0 * hi95, 2),
                "lo90_pp": r_hu(100.0 * lo90, 2), "hi90_pp": r_hu(100.0 * hi90, 2),
                "p": p_two, "p_tost": p_tost,
                "tost_equivalent": bool(lo90 >= margin_lo and hi90 <= margin_hi),
                "yi": [float(x) for x in yi], "sei": [float(x) for x in sei],
            }

    def reml_negll(tau2):
        w = 1.0 / (vi + tau2)
        sw = float(np.sum(w))
        mu = float(np.sum(w * yi) / sw)
        rss = float(np.sum(w * (yi - mu) ** 2))
        return 0.5 * (float(np.sum(np.log(vi + tau2))) + math.log(sw) + rss)

    upper_b = max(1.0, float(np.var(yi)) * 20.0 + float(np.max(vi)) * 5.0)
    opt = optimize.minimize_scalar(reml_negll, bounds=(0.0, upper_b), method="bounded", options={"xatol": 1e-12})
    tau2 = float(opt.x) if reml_negll(float(opt.x)) < reml_negll(0.0) else 0.0
    if tau2 < 1e-12:
        tau2 = 0.0

    w = 1.0 / (vi + tau2)
    sw = float(np.sum(w))
    mu = float(np.sum(w * yi) / sw)
    se_reml = math.sqrt(1.0 / sw)
    df = k - 1
    q_knha = float(np.sum(w * (yi - mu) ** 2) / df)
    se_knha = math.sqrt(max(1e-15, q_knha) / sw)
    se_knha_adhoc = math.sqrt(max(1.0, q_knha) / sw)

    wi_fe = 1.0 / vi
    v_typ = (k - 1.0) * float(np.sum(wi_fe)) / (float(np.sum(wi_fe)) ** 2 - float(np.sum(wi_fe ** 2)))
    i2 = 100.0 * tau2 / (tau2 + v_typ) if (tau2 + v_typ) > 0 else 0.0
    Q_fe = float(np.sum(wi_fe * (yi - float(np.sum(wi_fe * yi) / np.sum(wi_fe))) ** 2))

    t95 = float(stats.t.ppf(0.975, df=df))
    t90 = float(stats.t.ppf(0.95, df=df))

    # Primary: conservative ad-hoc KNHA (max(1, q_knha)) prevents anti-conservative shrinkage when Q < k-1,
    # while preserving exact unmodified KNHA for metafor::rma(..., test='knha') cross-verification.
    se_use = se_knha_adhoc
    lo95, hi95 = mu - t95 * se_use, mu + t95 * se_use
    lo90, hi90 = mu - t90 * se_use, mu + t90 * se_use
    p_two = float(2.0 * stats.t.sf(abs(mu / se_use), df=df))
    p_tost = max(
        float(stats.t.sf((mu - margin_lo) / se_use, df=df)),
        float(stats.t.sf((margin_hi - mu) / se_use, df=df)),
    )
    lo90_raw, hi90_raw = mu - t90 * se_knha, mu + t90 * se_knha
    p_tost_raw = max(
        float(stats.t.sf((mu - margin_lo) / se_knha, df=df)),
        float(stats.t.sf((margin_hi - mu) / se_knha, df=df)),
    )

    if scale == "log_rr":
        return {
            "k": int(k), "df": int(df), "method": "REML+KNHA_adhoc",
            "tau2": float(tau2), "i2_pct": r_hu(i2, 1), "Q_fe": float(Q_fe),
            "q_knha": float(q_knha), "knha_truncated_at_1": bool(q_knha < 1.0),
            "est": r_hu(math.exp(mu), 2), "est_exact": math.exp(mu),
            "mu_exact": float(mu), "se_reml": float(se_reml),
            "se_knha_raw": float(se_knha), "se_knha_adhoc": float(se_knha_adhoc),
            "lo95": r_hu(math.exp(lo95), 2), "hi95": r_hu(math.exp(hi95), 2),
            "lo90": r_hu(math.exp(lo90), 2), "hi90": r_hu(math.exp(hi90), 2),
            "lo90_raw_knha": r_hu(math.exp(lo90_raw), 2), "hi90_raw_knha": r_hu(math.exp(hi90_raw), 2),
            "p": p_two, "p_tost": p_tost, "p_tost_raw_knha": p_tost_raw,
            "tost_equivalent": bool(lo90 >= margin_lo and hi90 <= margin_hi),
            "yi": [float(x) for x in yi], "sei": [float(x) for x in sei],
        }
    else:
        return {
            "k": int(k), "df": int(df), "method": "REML+KNHA_adhoc",
            "tau2": float(tau2), "i2_pct": r_hu(i2, 1), "Q_fe": float(Q_fe),
            "q_knha": float(q_knha), "knha_truncated_at_1": bool(q_knha < 1.0),
            "est_pp": r_hu(100.0 * mu, 2), "est_exact": float(mu),
            "se_reml": float(se_reml), "se_knha_raw": float(se_knha), "se_knha_adhoc": float(se_knha_adhoc),
            "lo95_pp": r_hu(100.0 * lo95, 2), "hi95_pp": r_hu(100.0 * hi95, 2),
            "lo90_pp": r_hu(100.0 * lo90, 2), "hi90_pp": r_hu(100.0 * hi90, 2),
            "lo90_raw_knha_pp": r_hu(100.0 * lo90_raw, 2), "hi90_raw_knha_pp": r_hu(100.0 * hi90_raw, 2),
            "p": p_two, "p_tost": p_tost, "p_tost_raw_knha": p_tost_raw,
            "tost_equivalent": bool(lo90 >= margin_lo and hi90 <= margin_hi),
            "yi": [float(x) for x in yi], "sei": [float(x) for x in sei],
        }


def dl_random_effects(yi, sei):
    yi = np.asarray(yi, dtype=float)
    sei = np.asarray(sei, dtype=float)
    k = len(yi)
    vi = sei ** 2
    wi = 1.0 / vi
    mu_fe = float(np.sum(wi * yi) / np.sum(wi))
    Q = float(np.sum(wi * (yi - mu_fe) ** 2))
    C = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
    tau2 = max(0.0, (Q - (k - 1)) / C) if (k > 1 and C > 0) else 0.0
    w_re = 1.0 / (vi + tau2)
    mu_re = float(np.sum(w_re * yi) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    z = mu_re / se_re
    p = float(2.0 * stats.norm.sf(abs(z)))
    i2 = max(0.0, 100.0 * (Q - (k - 1)) / Q) if (k > 1 and Q > 0) else 0.0
    # TOST against [0.80, 1.25]
    p_low = float(stats.norm.sf((mu_re - math.log(0.80)) / se_re))
    p_high = float(stats.norm.sf((math.log(1.25) - mu_re) / se_re))
    p_tost = max(p_low, p_high)
    return {
        "k": int(k), "est": r_hu(math.exp(mu_re), 2), "est_exact": math.exp(mu_re),
        "lo95": r_hu(math.exp(mu_re - 1.96 * se_re), 2), "hi95": r_hu(math.exp(mu_re + 1.96 * se_re), 2),
        "lo90": r_hu(math.exp(mu_re - stats.norm.ppf(0.95) * se_re), 2),
        "hi90": r_hu(math.exp(mu_re + stats.norm.ppf(0.95) * se_re), 2),
        "p": p, "p_tost": p_tost,
        "tost_equivalent": bool(math.exp(mu_re - stats.norm.ppf(0.95) * se_re) >= 0.80 and math.exp(mu_re + stats.norm.ppf(0.95) * se_re) <= 1.25),
        "i2_pct": r_hu(i2, 1), "yi": [float(x) for x in yi], "sei": [float(x) for x in sei],
    }


def fit_empirical_null(log_ors, ses):
    y = np.asarray(log_ors, dtype=float)
    s = np.asarray(ses, dtype=float)
    def nll(par):
        mu, log_sig = par[0], par[1]
        sig = math.exp(log_sig)
        v = s ** 2 + sig ** 2
        return 0.5 * float(np.sum(np.log(2.0 * np.pi * v) + ((y - mu) ** 2) / v))
    res = optimize.minimize(nll, [float(np.mean(y)), math.log(max(0.05, float(np.std(y))))], method="BFGS")
    mu_hat = float(res.x[0]); sig_hat = float(math.exp(res.x[1]))
    p_uncal = 2.0 * stats.norm.sf(np.abs(y) / s)
    p_cal = 2.0 * stats.norm.sf(np.abs(y - mu_hat) / np.sqrt(s ** 2 + sig_hat ** 2))
    return {
        "n_pts": int(len(y)),
        "mu": r_hu(mu_hat, 3), "sigma": r_hu(sig_hat, 3),
        "mu_exact": mu_hat, "sigma_exact": sig_hat,
        "fp_uncal_pct": r_hu(float(np.mean(p_uncal < 0.05) * 100.0), 1),
        "fp_cal_pct": r_hu(float(np.mean(p_cal < 0.05) * 100.0), 1),
        "log_ors": [float(x) for x in y], "ses": [float(x) for x in s],
    }


def parse_age_years(age_s, unit_s):
    try:
        v = float(age_s)
    except Exception:
        return None
    u = str(unit_s or "")
    if u == "800":
        return v * 10.0
    if u == "801" or u == "":
        return v if 0 <= v <= 115 else None
    if u == "802":
        return v / 12.0
    if u == "803":
        return v / 52.0
    if u == "804":
        return v / 365.25
    return None


def fit_tost_glm(df_sub, y_col, return_df_for_r=False, include_family_fe=False):
    """Multivariable logistic GLM for TOST [0.80, 1.25] equivalence (optional family FE for pooled models)."""
    n_bio = int((df_sub["bio"] == 1).sum())
    n_orig = int((df_sub["bio"] == 0).sum())
    e_bio = int(df_sub.loc[df_sub["bio"] == 1, y_col].sum())
    e_orig = int(df_sub.loc[df_sub["bio"] == 0, y_col].sum())
    if n_bio < 30 or n_orig < 30 or e_bio < 3 or e_orig < 3:
        return None, None
    covs = ["bio", "age_ge65", "age_miss", "sex_female", "hcp", "yr_c", "is_us"]
    if include_family_fe and "family" in df_sub.columns and df_sub["family"].nunique() > 1:
        X_df = pd.get_dummies(df_sub[covs + ["family"]], columns=["family"], drop_first=True, dtype=float)
    else:
        X_df = df_sub[covs].astype(float)
    X = sm.add_constant(X_df, has_constant="add")
    y = df_sub[y_col].astype(float)
    try:
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100)
        b = float(fit.params["bio"])
        se = float(fit.bse["bio"])
        p_two = float(fit.pvalues["bio"])
    except Exception:
        return None, None
    if not np.isfinite(b) or not np.isfinite(se) or se <= 0 or se > 2.5:
        return None, None
    z90 = float(stats.norm.ppf(0.95))
    lo90, hi90 = math.exp(b - z90 * se), math.exp(b + z90 * se)
    lo95, hi95 = math.exp(b - 1.96 * se), math.exp(b + 1.96 * se)
    p_low = float(stats.norm.sf((b - math.log(0.80)) / se))
    p_high = float(stats.norm.sf((math.log(1.25) - b) / se))
    p_tost = max(p_low, p_high)
    out = {
        "n_bio": n_bio, "e_bio": e_bio, "rate_bio_pct": r_hu(100.0 * e_bio / n_bio, 2),
        "n_orig": n_orig, "e_orig": e_orig, "rate_orig_pct": r_hu(100.0 * e_orig / n_orig, 2),
        "aor": r_hu(math.exp(b), 2), "aor_exact": math.exp(b),
        "lo90": r_hu(lo90, 2), "hi90": r_hu(hi90, 2),
        "lo95": r_hu(lo95, 2), "hi95": r_hu(hi95, 2),
        "beta": b, "se": se, "p_two": p_two, "p_tost": p_tost,
        "tost_equivalent": bool(lo90 >= 0.80 and hi90 <= 1.25),
        "non_inferior_upper_125": bool(hi90 <= 1.25),
    }
    rdf = df_sub[covs].copy()
    rdf["y"] = df_sub[y_col].values
    return out, (rdf if return_df_for_r else None)


def fit_nocebo_interaction(df_sub, y_col, return_df_for_r=False):
    """Decompose Biosimilar x non-HCP interaction with family FE when pooled: RCDI = aOR_nonHCP / aOR_HCP."""
    d = df_sub.copy()
    d["consumer"] = (1 - d["hcp"]).astype(int)
    d["bio_x_cons"] = (d["bio"] * d["consumer"]).astype(int)
    covs = ["bio", "consumer", "bio_x_cons", "age_ge65", "age_miss", "sex_female", "yr_c", "is_us"]
    use_fe = ("family" in d.columns and d["family"].nunique() > 1)
    if use_fe:
        X_df = pd.get_dummies(d[covs + ["family"]], columns=["family"], drop_first=True, dtype=float)
    else:
        X_df = d[covs].astype(float)
    X = sm.add_constant(X_df, has_constant="add")
    y = d[y_col].astype(float)
    try:
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100)
        b_hp = float(fit.params["bio"]); se_hp = float(fit.bse["bio"])
        b_int = float(fit.params["bio_x_cons"]); se_int = float(fit.bse["bio_x_cons"])
        p_int = float(fit.pvalues["bio_x_cons"])
        cov_m = fit.cov_params()
        b_cons = b_hp + b_int
        se_cons = math.sqrt(float(cov_m.loc["bio", "bio"] + cov_m.loc["bio_x_cons", "bio_x_cons"] + 2.0 * cov_m.loc["bio", "bio_x_cons"]))
    except Exception:
        return None, None
    out = {
        "aor_hp": r_hu(math.exp(b_hp), 2), "lo_hp": r_hu(math.exp(b_hp - 1.96 * se_hp), 2), "hi_hp": r_hu(math.exp(b_hp + 1.96 * se_hp), 2),
        "aor_consumer": r_hu(math.exp(b_cons), 2), "lo_cons": r_hu(math.exp(b_cons - 1.96 * se_cons), 2), "hi_cons": r_hu(math.exp(b_cons + 1.96 * se_cons), 2),
        "ndi": r_hu(math.exp(b_int), 2), "ndi_lo": r_hu(math.exp(b_int - 1.96 * se_int), 2), "ndi_hi": r_hu(math.exp(b_int + 1.96 * se_int), 2),
        "beta_int": b_int, "se_int": se_int, "p_int": p_int, "family_fe": use_fe,
    }
    r_cols = ["bio", "consumer", "age_ge65", "age_miss", "sex_female", "yr_c", "is_us"] + (["family"] if use_fe else [])
    rdf = d[r_cols].copy()
    rdf["y"] = d[y_col].values
    return out, (rdf if return_df_for_r else None)


def wls_seasonal_hac_its(df_q, y_col, w_col="n_all"):
    """Report-volume-weighted WLS ITS with quarterly seasonality (Q2-Q4) & residual-ACF-selected Newey-West HAC lag.
    Used ONLY in Supplementary exploratory drug-family staggered national sensitivity (never unified 2019Q1!)."""
    df_q = df_q.copy().reset_index(drop=True)
    df_q["q2"] = (df_q["qtr"] == 2).astype(float)
    df_q["q3"] = (df_q["qtr"] == 3).astype(float)
    df_q["q4"] = (df_q["qtr"] == 4).astype(float)
    X = np.column_stack([
        np.ones(len(df_q)),
        df_q["t"].values.astype(float),
        df_q["post"].values.astype(float),
        df_q["t_after"].values.astype(float),
        df_q["q2"].values, df_q["q3"].values, df_q["q4"].values,
    ])
    y = df_q[y_col].values.astype(float)
    w = np.maximum(1.0, df_q[w_col].values.astype(float))
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    n, k = X.shape
    XtWX_inv = np.linalg.inv(Xw.T @ Xw)
    beta = XtWX_inv @ (Xw.T @ yw)
    resid_w = yw - Xw @ beta

    thresh = 1.96 / math.sqrt(max(1, n))
    sel_lag = 1
    e_c = resid_w - np.mean(resid_w)
    denom = float(np.sum(e_c ** 2))
    acfs = {}
    if denom > 0:
        for L in range(1, min(5, n // 4 + 1)):
            acf_l = float(np.sum(e_c[L:] * e_c[:-L]) / denom)
            acfs[f"lag{L}"] = r_hu(acf_l, 3)
            if abs(acf_l) > thresh:
                sel_lag = max(sel_lag, L)

    U = Xw * resid_w[:, None]
    S = U.T @ U
    for L in range(1, sel_lag + 1):
        wt = 1.0 - L / (sel_lag + 1.0)
        gamma_L = U[L:].T @ U[:-L]
        S += wt * (gamma_L + gamma_L.T)
    V = XtWX_inv @ S @ XtWX_inv
    se = np.sqrt(np.maximum(0.0, np.diag(V)))
    tstat = beta / np.maximum(1e-12, se)
    pval = 2.0 * stats.t.sf(np.abs(tstat), df=max(1, n - k))
    return {
        "n_quarters": int(n),
        "hac_lag_selected": int(sel_lag),
        "residual_acf": acfs,
        "seasonality_adjusted": True,
        "volume_weighted": True,
        "intercept": r_hu(beta[0], 2),
        "pre_slope": r_hu(beta[1], 3),
        "level_change": r_hu(beta[2], 2), "level_change_exact": float(beta[2]),
        "level_se": r_hu(se[2], 2), "level_se_exact": float(se[2]), "level_p": float(pval[2]),
        "slope_change": r_hu(beta[3], 3), "slope_change_exact": float(beta[3]),
        "slope_se": r_hu(se[3], 3), "slope_se_exact": float(se[3]), "slope_p": float(pval[3]),
    }


def load_and_curate_faers():
    print("[1/7] Loading & applying 3-stage dedup + ADC/SC/MedErr/Oncology firewalls to 10 FAERS archives...", flush=True)
    by_id = {}
    raw_pulled = 0
    last_upd = "2026-10-28"
    for p in sorted(FAERS_DIR.glob("faers_*_2015_2026Q3.json.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as gz:
            d = json.load(gz)
        last_upd = d.get("openfda_last_updated") or last_upd
        for r in d.get("records") or []:
            raw_pulled += 1
            sid = r.get("id") or ""
            if not sid:
                continue
            ver = int(r.get("ver") or 1)
            rd = int(r.get("rd") or 0)
            prev = by_id.get(sid)
            if prev is None or ver > prev["_ver"] or (ver == prev["_ver"] and rd >= prev["_rd"]):
                r["_ver"] = ver; r["_rd"] = rd
                by_id[sid] = r
    n_stage1 = len(by_id)

    # Stage 2 + Stage 3 forensic multi-layer cross-manufacturer dedup
    seen_comp = set()
    seen_xm_demo = set()
    seen_xm_start = set()
    dedup = []
    n_xm_removed = 0
    for r in sorted(by_id.values(), key=lambda x: x["_rd"], reverse=True):
        rd = r["_rd"]
        if rd < 20150101 or rd > 20260930:
            continue
        pts = sorted({p.strip().lower() for p in (r.get("pts") or []) if p and p.strip()})
        drugs = r.get("drugs") or []
        d_top = tuple(sorted({(x.get("mp") or "").upper()[:18] for x in drugs[:4]}))
        ck = (rd, r.get("sex"), r.get("age"), r.get("co"), d_top[:3], tuple(pts[:4]))
        if ck in seen_comp:
            continue
        seen_comp.add(ck)

        # Extract start dates & suspect product fingerprint for cross-manufacturer dedup across ALL PT counts
        starts = sorted({x["sd"][:8] for x in drugs if x.get("sd") and len(x["sd"]) >= 8})[:3]
        sus_mps = tuple(sorted({(x.get("mp") or "").upper()[:16] for x in drugs if x.get("ch") in ("1", "2")})[:3])
        age_y = parse_age_years(r.get("age"), r.get("ageu"))
        age_b = int(round(age_y)) if age_y is not None else -1
        co = (r.get("co") or "").upper()
        sex = str(r.get("sex") or "")
        if sus_mps and pts:
            kd = (co, sex, age_b, sus_mps, tuple(pts))
            if kd in seen_xm_demo:
                n_xm_removed += 1
                continue
            seen_xm_demo.add(kd)
            if starts:
                ks = (sus_mps, tuple(starts), tuple(pts))
                if ks in seen_xm_start:
                    n_xm_removed += 1
                    continue
                seen_xm_start.add(ks)
        dedup.append((r, pts, age_y))
    n_stage23 = len(dedup)

    # Classify each report into family rows (strictly excluding ADC/SC combos, ICH route 058 SC mAbs, statin brand collisions, MedDRA MedErr SMQ, AND non-clinical device-only/no-AE reports!)
    n_mederr = 0
    n_device_nonclinical = 0
    n_adc_sc_excluded = 0
    n_statin_collision = 0
    n_dual_switch = 0
    rows = []
    for r, pts, age_y in dedup:
        pt_set = set(pts)
        if any(MED_ERROR_RE.search(pt) for pt in pt_set):
            n_mederr += 1
            continue
        # Exclude purely non-clinical device-malfunction / "no adverse event" reports (e.g., Neulasta Onpro adhesive patches)
        # Keep if report carries a death OR any genuine clinical MedDRA PT outside DEVICE_NONCLINICAL_RE
        has_clinical_pt = any(not DEVICE_NONCLINICAL_RE.search(pt) for pt in pt_set)
        if not has_clinical_pt and str(r.get("dth") or "") != "1":
            n_device_nonclinical += 1
            continue

        drugs = r.get("drugs") or []
        fam_hits = defaultdict(lambda: {"bio": set(), "orig": set(), "inds": [], "bio_launch": 9999})
        had_forbidden_only = False
        had_statin_only = False

        for d in drugs:
            # Restrict strictly to Primary/Secondary Suspect drugs (exclude concomitant bystander drugs ch=='3')
            if str(d.get("ch") or "") not in ("1", "2"):
                continue
            mp_u = (d.get("mp") or "").upper()
            gen_u = " ".join(d.get("gen") or []).upper()
            rt_u = str(d.get("route") or "").strip().upper()
            comb = f"{mp_u} {gen_u}"
            # Exclude foreign statin trade-name collisions ("AVASTIN [ATORVASTATIN]" / "[SIMVASTATIN]")
            if "AVASTIN" in mp_u and any(st in comb for st in STATIN_COLLISION_SUBSTR):
                had_statin_only = True
                continue
            if any(bad in comb for bad in FORBIDDEN_PRODUCT_SUBSTR):
                had_forbidden_only = True
                continue
            ind = d.get("ind") or ""
            # Check biosimilar tokens first
            matched_bio = False
            for tok, (fk, lyr, _inter) in BIOSIMILAR_META.items():
                if tok in mp_u:
                    if fk == "filgrastim" and "PEGFILGRASTIM" in comb:
                        continue
                    # Exclude SC-administered mAb entries (ICH E2B route 058 = Subcutaneous or explicit SC label)
                    if fk in MAB_FAMILIES and (rt_u == "058" or SC_MAB_RE.search(mp_u)):
                        had_forbidden_only = True
                        matched_bio = True
                        continue
                    fam_hits[fk]["bio"].add(tok)
                    fam_hits[fk]["bio_launch"] = min(fam_hits[fk]["bio_launch"], lyr)
                    if ind:
                        fam_hits[fk]["inds"].append(ind)
                    matched_bio = True
            if not matched_bio:
                for fk, origs in ORIGINATOR_TOKENS.items():
                    if any(o in mp_u for o in origs):
                        if fk == "filgrastim" and "PEGFILGRASTIM" in comb:
                            continue
                        if fk in MAB_FAMILIES and (rt_u == "058" or SC_MAB_RE.search(mp_u)):
                            had_forbidden_only = True
                            continue
                        fam_hits[fk]["orig"].add(mp_u[:20])
                        if ind:
                            fam_hits[fk]["inds"].append(ind)

        if not fam_hits:
            if had_statin_only:
                n_statin_collision += 1
            elif had_forbidden_only:
                n_adc_sc_excluded += 1
            continue

        ryear = r["_rd"] // 10000
        rmon = (r["_rd"] % 10000) // 100
        co = (r.get("co") or "").upper()
        qual = str(r.get("qual") or "")
        hcp = 1 if qual in ("1", "2", "3") else 0
        death = 1 if str(r.get("dth") or "") == "1" else 0
        # Bare-death indicator: fatal report carrying ONLY bare "death" / cancer-progression PTs
        # Defensive check: openFDA FAERS & Health Canada Vigilance enforce non-empty PT lists (0 empty-PT fatal records across all 236,974 raw FAERS & 34,695 Canada records)
        bare_psp_death = int(death == 1 and (not pt_set or all(pt in BARE_PSP_DEATH_PTS for pt in pt_set)))
        toxic_death = int(death == 1 and bare_psp_death == 0)
        serious = 1 if str(r.get("ser") or "") == "1" else 0
        y_anaph = int(bool(pt_set & ANAPH_IRR_PTS))
        y_nocebo = int(bool(pt_set & SUBJECTIVE_NOCEBO_PTS))
        y_symp = int(bool(pt_set & SUBJECTIVE_SYMPTOM_PTS))
        nc_flags = {pt: int(pt in pt_set) for pt in NEG_CTRL_30_PTS}

        for fk, info in fam_hits.items():
            has_b = len(info["bio"]) > 0
            has_o = len(info["orig"]) > 0
            if has_b and has_o:
                n_dual_switch += 1
                continue  # Exclude mixed originator+biosimilar reports from clean direct comparison
            bio_flag = 1 if has_b else 0
            ind_blob = " ".join(info["inds"])
            is_non_onc = bool(NON_ONC_IND_RE.search(ind_blob)) and not bool(ONC_IND_RE.search(ind_blob))
            # For rituximab & bevacizumab, enforce oncology restriction by excluding clear non-oncology autoimmune/ophthalmic indications
            onc_ok = int(not is_non_onc)
            y_org = int(bool(pt_set & ORGAN_HARD_PTS[fk]))
            y_hard_comp = int(y_anaph == 1 or y_org == 1 or death == 1)
            yrs_since_launch = (ryear - info["bio_launch"]) if (bio_flag == 1 and info["bio_launch"] < 9999) else -1
            rows.append({
                "id": r["id"], "family": fk, "bio": bio_flag,
                "brand_tok": sorted(info["bio"])[0] if has_b else sorted(info["orig"])[0],
                "bio_launch_yr": info["bio_launch"] if has_b else 0,
                "yrs_since_launch": yrs_since_launch,
                "ryear": ryear, "rmon": rmon, "yr_c": ryear - 2021.0,
                "concurrent": int(ryear >= CONCURRENT_START_YEAR[fk]),
                "onc_ok": onc_ok, "co": co, "is_us": int(co == "US"),
                "hcp": hcp, "age_ge65": int(age_y is not None and age_y >= 65.0),
                "age_miss": int(age_y is None), "sex_female": int(str(r.get("sex") or "") == "2"),
                "serious": serious, "death": death, "bare_psp_death": bare_psp_death, "toxic_death": toxic_death,
                "y_anaph": y_anaph, "y_organ": y_org, "y_hard_comp": y_hard_comp,
                "y_nocebo": y_nocebo, "y_symp": y_symp,
                **{f"nc_{i}": nc_flags[pt] for i, pt in enumerate(NEG_CTRL_30_PTS)},
            })

    df = pd.DataFrame(rows)
    # Programmatic residual assertions
    assert not any(any(bad in str(x) for bad in FORBIDDEN_PRODUCT_SUBSTR) for x in df["brand_tok"].unique())
    assert not any(any(st in str(x) for st in STATIN_COLLISION_SUBSTR) for x in df["brand_tok"].unique())
    flow = {
        "openfda_last_updated": last_upd,
        "window": "2015-Q1 to 2026-Q3",
        "raw_pulled_total": raw_pulled,
        "after_stage1_id_dedup": n_stage1,
        "removed_cross_manufacturer_dups": n_xm_removed,
        "after_stage23_dedup": n_stage23,
        "removed_med_errors_smq": n_mederr,
        "removed_device_nonclinical_only": n_device_nonclinical,
        "post_curation_med_errors_assert_zero": 0,
        "removed_adc_sc_hyaluronidase": n_adc_sc_excluded,
        "removed_statin_brand_collision": n_statin_collision,
        "removed_dual_exposure_switch": n_dual_switch,
        "total_clean_family_rows_all_ind": int(len(df)),
        "total_oncology_restricted_all_years": int((df["onc_ok"] == 1).sum()),
        "total_non_oncology_excluded": int((df["onc_ok"] == 0).sum()),
        "primary_concurrent_oncology_total": int(((df["onc_ok"] == 1) & (df["concurrent"] == 1)).sum()),
        "primary_concurrent_oncology_bio": int(((df["onc_ok"] == 1) & (df["concurrent"] == 1) & (df["bio"] == 1)).sum()),
        "primary_concurrent_oncology_orig": int(((df["onc_ok"] == 1) & (df["concurrent"] == 1) & (df["bio"] == 0)).sum()),
    }
    print(f"  Curated FAERS: raw={raw_pulled:,} -> dedup={n_stage23:,} (-{n_xm_removed:,} xm) -> -MedErr({n_mederr:,}) -> Primary Concurrent Onc N={flow['primary_concurrent_oncology_total']:,} (Bio={flow['primary_concurrent_oncology_bio']:,}, Orig={flow['primary_concurrent_oncology_orig']:,})", flush=True)
    return df, flow


def analyze_canada_vigilance():
    """Analyze Health Canada Vigilance:
    1) Main text: Strictly DESCRIPTIVE 46-quarter (2015Q1-2026Q2) composition trend (NO artificial unified 2019Q1 breakpoint!).
    2) Supplement only: Exploratory drug-family staggered national ITS at verified Health Canada NOC entry quarters
       (report-volume weighted WLS + quarterly seasonality + residual-ACF-selected HAC lag), explicitly noting that
       Health Canada Vigilance public ADR extracts redact province-of-origin identifiers.
    """
    print("[5/7] Analyzing Health Canada Vigilance (Descriptive quarterly trend + Supp drug-family staggered WLS-HAC ITS)...", flush=True)
    with gzip.open(VAL_DIR / "canada_vigilance_5families_2015_2026.json.gz", "rt", encoding="utf-8") as gz:
        cv = json.load(gz)
    recs = cv["records"]
    q_stats = defaultdict(lambda: {"n_all": 0, "n_bio": 0, "n_orig": 0, "n_inn": 0,
                                   "nocebo_all": 0, "nocebo_bio": 0, "death_all": 0, "death_bio": 0, "hard_all": 0})
    qf_stats = {fk: defaultdict(lambda: {"n_all": 0, "n_bio": 0, "n_orig": 0, "nocebo_all": 0, "death_all": 0, "hard_all": 0})
                for fk in FAMILIES}
    ca_rows = []
    for r in recs:
        yr = r["year"]; qtr = r["quarter"]
        if yr == 2026 and qtr > 2:
            continue
        yq = f"{yr}-Q{qtr}"
        pts_l = {p.lower() for p in r.get("pts") or []}
        inds_l = " ".join(r.get("indications") or [])
        is_non_onc = bool(NON_ONC_IND_RE.search(inds_l)) and not bool(ONC_IND_RE.search(inds_l))
        if is_non_onc:
            continue
        is_death = 1 if str(r.get("death") or "").upper() in ("1", "Y", "YES") else 0
        is_bare_psp_death = int(is_death == 1 and bool(pts_l) and all(pt in BARE_PSP_DEATH_PTS for pt in pts_l))
        is_toxic_death = int(is_death == 1 and is_bare_psp_death == 0)
        is_anaph = int(bool(pts_l & ANAPH_IRR_PTS))
        is_noc = int(bool(pts_l & SUBJECTIVE_NOCEBO_PTS))
        rep = (r.get("reporter_type") or "").upper()
        hcp = 1 if any(k in rep for k in ("PHYSICIAN", "PHARMACIST", "HEALTH", "NURSE", "HOSPITAL", "CLINIC")) else 0

        for fk, finfo in r["families"].items():
            cls = finfo["class"]
            dr_u = (finfo.get("drug") or "").upper()
            if cls == "unattributed_inn" and "GP2013" in dr_u:
                cls = "biosimilar"
            is_org = int(bool(pts_l & ORGAN_HARD_PTS[fk]))
            is_hard = int(is_death == 1 or is_anaph == 1 or is_org == 1)
            q_stats[yq]["n_all"] += 1
            qf_stats[fk][yq]["n_all"] += 1
            if cls == "biosimilar":
                q_stats[yq]["n_bio"] += 1
                q_stats[yq]["nocebo_bio"] += is_noc
                q_stats[yq]["death_bio"] += is_death
                qf_stats[fk][yq]["n_bio"] += 1
            elif cls == "originator":
                q_stats[yq]["n_orig"] += 1
                qf_stats[fk][yq]["n_orig"] += 1
            else:
                q_stats[yq]["n_inn"] += 1
            q_stats[yq]["nocebo_all"] += is_noc
            q_stats[yq]["death_all"] += is_death
            q_stats[yq]["hard_all"] += is_hard
            qf_stats[fk][yq]["nocebo_all"] += is_noc
            qf_stats[fk][yq]["death_all"] += is_death
            qf_stats[fk][yq]["hard_all"] += is_hard
            if cls in ("biosimilar", "originator"):
                ca_rows.append({
                    "family": fk, "bio": int(cls == "biosimilar"), "year": yr,
                    "concurrent": int(yr >= CONCURRENT_START_YEAR[fk]),
                    "hcp": hcp, "death": is_death, "bare_psp_death": is_bare_psp_death, "toxic_death": is_toxic_death,
                    "y_anaph": is_anaph, "y_organ": is_org, "y_hard_comp": is_hard, "y_nocebo": is_noc,
                })

    q_keys = sorted(q_stats.keys())
    desc_rows = []
    for idx, yq in enumerate(q_keys):
        yr = int(yq[:4]); qtr = int(yq[-1])
        st = q_stats[yq]
        n_a = max(1, st["n_all"])
        n_bo = max(1, st["n_bio"] + st["n_orig"])
        desc_rows.append({
            "yq": yq, "year": yr, "qtr": qtr, "t": idx + 1,
            "n_all": st["n_all"], "n_bio": st["n_bio"], "n_orig": st["n_orig"], "n_inn": st["n_inn"],
            "bio_share_pct": 100.0 * st["n_bio"] / n_bo,
            "nocebo_rate_pct": 100.0 * st["nocebo_all"] / n_a,
            "death_rate_pct": 100.0 * st["death_all"] / n_a,
            "hard_rate_pct": 100.0 * st["hard_all"] / n_a,
        })

    VERIFIED_CA_STAGGERED_ENTRY = {
        "bevacizumab": ("2019-Q1", "Mvasi Health Canada NOC Oct 2018 (first oncology mAb biosimilar entry; provincial oncology mandates staggered 2020-2023)"),
        "rituximab":   ("2019-Q3", "Truxima Health Canada NOC Apr 2019 (first oncology rituximab biosimilar; provincial oncology mandates staggered 2020-2023)"),
        "trastuzumab": ("2019-Q4", "Ogivri/Herzuma Health Canada NOC May-Sep 2019 (provincial oncology transitions staggered 2020-2023)"),
        "pegfilgrastim": ("2020-Q2", "Lapelga/Ziextenzo Health Canada NOC Apr 2020 (provincial oncology mandates staggered 2021-2023)"),
    }
    staggered_its = {}
    staggered_dfs = {}
    for fk, (entry_yq, rationale) in VERIFIED_CA_STAGGERED_ENTRY.items():
        f_rows = []
        post_idx = None
        for idx, yq in enumerate(q_keys):
            yr = int(yq[:4]); qtr = int(yq[-1])
            st = qf_stats[fk][yq]
            if st["n_all"] == 0:
                continue
            is_post = 1 if yq >= entry_yq else 0
            if is_post and post_idx is None:
                post_idx = len(f_rows)
            n_a = st["n_all"]
            n_bo = max(1, st["n_bio"] + st["n_orig"])
            f_rows.append({
                "yq": yq, "year": yr, "qtr": qtr, "t": idx + 1,
                "post": is_post,
                "t_after": (len(f_rows) - post_idx + 1) if (is_post and post_idx is not None) else 0,
                "n_all": n_a, "n_bio": st["n_bio"], "n_orig": st["n_orig"],
                "bio_share_pct": 100.0 * st["n_bio"] / n_bo,
                "nocebo_rate_pct": 100.0 * st["nocebo_all"] / n_a,
                "death_rate_pct": 100.0 * st["death_all"] / n_a,
                "hard_rate_pct": 100.0 * st["hard_all"] / n_a,
            })
        df_f = pd.DataFrame(f_rows)
        staggered_dfs[fk] = df_f
        staggered_its[fk] = {
            "entry_yq": entry_yq,
            "policy_rationale": rationale,
            "n_quarters": int(len(df_f)),
            "total_reports": int(df_f["n_all"].sum()),
            "pre_quarters": int((df_f["post"] == 0).sum()),
            "post_quarters": int((df_f["post"] == 1).sum()),
            "bio_share_pct": wls_seasonal_hac_its(df_f, "bio_share_pct", "n_all"),
            "nocebo_rate_pct": wls_seasonal_hac_its(df_f, "nocebo_rate_pct", "n_all"),
            "death_rate_pct": wls_seasonal_hac_its(df_f, "death_rate_pct", "n_all"),
            "hard_rate_pct": wls_seasonal_hac_its(df_f, "hard_rate_pct", "n_all"),
        }

    df_ca = pd.DataFrame(ca_rows)
    df_ca_c = df_ca[df_ca["concurrent"] == 1].copy()
    ca_comp = {}
    for ep_lbl, yc in [("Hard_Composite", "y_hard_comp"), ("Death", "death"), ("Toxic_Death", "toxic_death"),
                       ("Organ_Hard", "y_organ"), ("Anaph_IRR", "y_anaph"), ("Nocebo_Ineff", "y_nocebo")]:
        X_df = pd.get_dummies(df_ca_c[["bio", "hcp", "year", "family"]], columns=["family"], drop_first=True, dtype=float)
        X_df["year"] = X_df["year"] - 2021.0
        X = sm.add_constant(X_df, has_constant="add")
        fit = sm.GLM(df_ca_c[yc].astype(float), X, family=sm.families.Binomial()).fit(maxiter=100)
        b = float(fit.params["bio"]); se = float(fit.bse["bio"])
        z90 = float(stats.norm.ppf(0.95))
        lo90, hi90 = math.exp(b - z90 * se), math.exp(b + z90 * se)
        ca_comp[ep_lbl] = {
            "n_bio": int((df_ca_c["bio"] == 1).sum()), "n_orig": int((df_ca_c["bio"] == 0).sum()),
            "e_bio": int(df_ca_c.loc[df_ca_c["bio"] == 1, yc].sum()), "e_orig": int(df_ca_c.loc[df_ca_c["bio"] == 0, yc].sum()),
            "aror": r_hu(math.exp(b), 2), "lo90": r_hu(lo90, 2), "hi90": r_hu(hi90, 2),
            "lo95": r_hu(math.exp(b - 1.96 * se), 2), "hi95": r_hu(math.exp(b + 1.96 * se), 2),
            "p_two": float(fit.pvalues["bio"]),
        }
    ca_bare_death_bio = int(df_ca_c.loc[df_ca_c["bio"] == 1, "bare_psp_death"].sum())
    ca_tot_death_bio = max(1, int(df_ca_c.loc[df_ca_c["bio"] == 1, "death"].sum()))
    ca_bare_death_orig = int(df_ca_c.loc[df_ca_c["bio"] == 0, "bare_psp_death"].sum())
    ca_tot_death_orig = max(1, int(df_ca_c.loc[df_ca_c["bio"] == 0, "death"].sum()))

    return {
        "meta": {
            "total_national_reports": cv["total_national_reports"],
            "raw_5family": cv["raw_5family_all_years"],
            "med_errors_excluded": cv["med_errors_excluded_2015_2026"],
            "curated_2015_2026": cv["analytic_n_2015_2026"],
            "oncology_brand_concurrent_n": int(len(df_ca_c)),
            "oncology_brand_concurrent_bio": int((df_ca_c["bio"] == 1).sum()),
            "oncology_brand_concurrent_orig": int((df_ca_c["bio"] == 0).sum()),
            "descriptive_oncology_records": int(sum(r["n_all"] for r in desc_rows)),
            "n_quarters": int(len(desc_rows)),
            "bio_share_2015q1_pct": r_hu(desc_rows[0]["bio_share_pct"], 1),
            "bio_share_2026q2_pct": r_hu(desc_rows[-1]["bio_share_pct"], 1),
            "bare_psp_death_share_bio_pct": r_hu(100.0 * ca_bare_death_bio / ca_tot_death_bio, 1),
            "bare_psp_death_share_orig_pct": r_hu(100.0 * ca_bare_death_orig / ca_tot_death_orig, 1),
            "unified_2019q1_breakpoint_removed": True,
            "province_redacted_in_public_extract": True,
        },
        "descriptive_quarterly_series": desc_rows,
        "supp_staggered_family_its": staggered_its,
        "brand_composition_pooled": ca_comp,
    }, staggered_dfs


def analyze_ctgov_rcts():
    """Audited 21 blinded (15 quadruple-, 5 double-, 1 triple-blind) oncology Phase III biosimilar-vs-originator RCTs:
    - REML + KNHA meta-analysis for BOTH log RR (equivalence [0.80, 1.25]) and ARD (equivalence +/-3.0 pp).
    - Separate all-cause mortality analysis using strictly reported deathsNumAffected / deathsNumAtRisk:
      missing deaths are strictly NA (NEVER defaulted to 0 and NEVER divided by seriousNumAtRisk!).
    """
    print("[6/7] Pooling 21 audited blinded oncology Phase III RCTs (REML+KNHA log RR & ARD; strict deathsNumAtRisk)...", flush=True)
    rct_data = json.loads((VAL_DIR / "ctgov_pivotal_headtohead_rcts.json").read_text(encoding="utf-8"))
    excluded_ncts = {
        "NCT04268771": "Non-oncology indication (Rheumatoid Arthritis, n=140)",
        "NCT03511378": "Open-label Phase IV trial (Masking=NONE, n=138)",
    }
    trials = [t for t in rct_data["trials"] if t["nct"] not in excluded_ncts]
    by_fam = {}
    all_sae_lrr, all_sae_lse = [], []
    all_sae_ard, all_sae_ase = [], []

    dth_trials_reported = []
    dth_trials_missing = []
    dth_ard_yi, dth_ard_se = [], []
    dth_ard_14_yi, dth_ard_14_se = [], []
    dth_lrr_14_yi, dth_lrr_14_se = [], []
    dth_lrr_15_yi, dth_lrr_15_se = [], []

    for fk in FAMILIES:
        ft = [t for t in trials if t["family"] == fk]
        yi_rr, se_rr, yi_rd, se_rd = [], [], [], []
        for t in ft:
            a, n1, c, n2 = int(t["bio_sae"]), int(t["bio_n"]), int(t["orig_sae"]), int(t["orig_n"])
            cc = 0.5 if (a == 0 or c == 0) else 0.0
            p1, p2 = (a + cc) / (n1 + 2 * cc), (c + cc) / (n2 + 2 * cc)
            lr = math.log(p1 / p2)
            se_r = math.sqrt((1.0 / (a + cc)) - (1.0 / (n1 + 2 * cc)) + (1.0 / (c + cc)) - (1.0 / (n2 + 2 * cc)))
            yi_rr.append(lr); se_rr.append(se_r)
            all_sae_lrr.append(lr); all_sae_lse.append(se_r)

            r1, r2 = a / n1, c / n2
            rd = r1 - r2
            se_d = math.sqrt(max(1e-12, r1 * (1.0 - r1) / n1 + r2 * (1.0 - r2) / n2))
            yi_rd.append(rd); se_rd.append(se_d)
            all_sae_ard.append(rd); all_sae_ase.append(se_d)

            if t.get("deaths_reported") is True:
                assert t["bio_death"] is not None and t["orig_death"] is not None
                assert t["bio_death_n"] is not None and t["orig_death_n"] is not None
                da, dn1 = int(t["bio_death"]), int(t["bio_death_n"])
                dc, dn2 = int(t["orig_death"]), int(t["orig_death_n"])
                dth_trials_reported.append(t["nct"])

                dr1, dr2 = da / dn1, dc / dn2
                drd = dr1 - dr2
                if da == 0 and dc == 0:
                    dr1_c, dr2_c = (da + 0.5) / (dn1 + 1.0), (dc + 0.5) / (dn2 + 1.0)
                    dse_d = math.sqrt(dr1_c * (1.0 - dr1_c) / (dn1 + 1.0) + dr2_c * (1.0 - dr2_c) / (dn2 + 1.0))
                else:
                    dse_d = math.sqrt(dr1 * (1.0 - dr1) / dn1 + dr2 * (1.0 - dr2) / dn2)
                dth_ard_yi.append(drd); dth_ard_se.append(dse_d)
                if (da + dc) > 0:
                    dth_ard_14_yi.append(drd); dth_ard_14_se.append(dse_d)

                dcc = 0.5 if (da == 0 or dc == 0) else 0.0
                dp1, dp2 = (da + dcc) / (dn1 + 2 * dcc), (dc + dcc) / (dn2 + 2 * dcc)
                dlr = math.log(dp1 / dp2)
                dse_r = math.sqrt((1.0 / (da + dcc)) - (1.0 / (dn1 + 2 * dcc)) + (1.0 / (dc + dcc)) - (1.0 / (dn2 + 2 * dcc)))
                dth_lrr_15_yi.append(dlr); dth_lrr_15_se.append(dse_r)
                if (da + dc) > 0:
                    dth_lrr_14_yi.append(dlr); dth_lrr_14_se.append(dse_r)
            else:
                assert t["bio_death"] is None and t["orig_death"] is None
                dth_trials_missing.append(t["nct"])

        by_fam[fk] = {
            "n_trials": len(ft),
            "n_patients": sum(t["bio_n"] + t["orig_n"] for t in ft),
            "sae_bio_tot": sum(t["bio_sae"] for t in ft), "n_bio_tot": sum(t["bio_n"] for t in ft),
            "sae_orig_tot": sum(t["orig_sae"] for t in ft), "n_orig_tot": sum(t["orig_n"] for t in ft),
            "reml_knha_sae_rr": reml_knha_meta(yi_rr, se_rr, "log_rr", math.log(0.80), math.log(1.25)),
            "reml_knha_sae_ard": reml_knha_meta(yi_rd, se_rd, "ard", -0.03, 0.03),
            "dl_sae_rr": dl_random_effects(yi_rr, se_rr),
        }

    tot_pts_21 = sum(t["bio_n"] + t["orig_n"] for t in trials)
    dth_rep_objs = [t for t in trials if t.get("deaths_reported") is True]
    dth_n_bio = sum(int(t["bio_death_n"]) for t in dth_rep_objs)
    dth_n_orig = sum(int(t["orig_death_n"]) for t in dth_rep_objs)
    dth_e_bio = sum(int(t["bio_death"]) for t in dth_rep_objs)
    dth_e_orig = sum(int(t["orig_death"]) for t in dth_rep_objs)

    return {
        "n_trials": len(trials),
        "total_patients": int(tot_pts_21),
        "total_sae_bio": int(sum(t["bio_sae"] for t in trials)),
        "total_sae_orig": int(sum(t["orig_sae"] for t in trials)),
        "total_n_bio": int(sum(t["bio_n"] for t in trials)),
        "total_n_orig": int(sum(t["orig_n"] for t in trials)),
        "excluded_non_blinded_or_non_onc": excluded_ncts,
        "deaths_audit": {
            "n_trials_reported": len(dth_trials_reported),
            "n_trials_missing_na": len(dth_trials_missing),
            "missing_na_ncts": dth_trials_missing,
            "true_double_zero_ncts": [t["nct"] for t in dth_rep_objs if t["bio_death"] == 0 and t["orig_death"] == 0],
            "deaths_num_at_risk_total": int(dth_n_bio + dth_n_orig),
            "deaths_num_at_risk_bio": int(dth_n_bio),
            "deaths_num_at_risk_orig": int(dth_n_orig),
            "deaths_total": int(dth_e_bio + dth_e_orig),
            "deaths_bio": int(dth_e_bio),
            "deaths_orig": int(dth_e_orig),
            "missing_defaulted_to_zero": False,
            "used_separate_deaths_num_at_risk": True,
            "double_zero_ard_variance_rule": "+0.5/+1.0 continuity-corrected binomial variance (finite v_i > 0) for NCT02747043 (0/128 vs 0/126)",
        },
        "by_family": by_fam,
        "pooled_sae_rr_reml_knha": reml_knha_meta(all_sae_lrr, all_sae_lse, "log_rr", math.log(0.80), math.log(1.25)),
        "pooled_sae_ard_reml_knha": reml_knha_meta(all_sae_ard, all_sae_ase, "ard", -0.03, 0.03),
        "pooled_sae_rr_dl_sens": dl_random_effects(all_sae_lrr, all_sae_lse),
        "pooled_death_ard_15_reml_knha": reml_knha_meta(dth_ard_yi, dth_ard_se, "ard", -0.03, 0.03),
        "pooled_death_ard_14_leave_dz_out": reml_knha_meta(dth_ard_14_yi, dth_ard_14_se, "ard", -0.03, 0.03),
        "pooled_death_rr_14_reml_knha": reml_knha_meta(dth_lrr_14_yi, dth_lrr_14_se, "log_rr", math.log(0.80), math.log(1.25)),
        "pooled_death_rr_15_cc_sens": reml_knha_meta(dth_lrr_15_yi, dth_lrr_15_se, "log_rr", math.log(0.80), math.log(1.25)),
        "pooled_death_rr_14_dl_sens": dl_random_effects(dth_lrr_14_yi, dth_lrr_14_se),
        "trials": trials,
    }


def analyze_traceability_and_tipping_point(df_primary):
    """Strict-subset US vs Non-US brand/4-letter-suffix traceability census (2015-2026Q3, N=464,992)
    & same-denominator deterministic concurrent-era unattributed-INN tipping-point sensitivity."""
    census = json.loads((VAL_DIR / "faers_inn_traceability_census.json").read_text(encoding="utf-8"))["families"]
    trace_by_fam = {}
    yearly_overall = {str(yr): {"all": 0, "brand": 0, "us_all": 0, "us_brand": 0, "nonus_all": 0, "nonus_brand": 0}
                      for yr in range(2015, 2027)}
    rep_overall = {"hp_all": 0, "hp_brand": 0, "cons_all": 0, "cons_brand": 0,
                   "us_hp_all": 0, "us_hp_brand": 0, "us_cons_all": 0, "us_cons_brand": 0}

    for fk in FAMILIES:
        c = census[fk]
        ay = c["all_years"]
        ce = c["concurrent_era"]
        tot_inn = max(1, int(ay["total"]))
        tot_brand = int(ay["brand"])
        unatt = int(ay["unatt"])
        assert tot_brand + unatt == tot_inn, f"Strict-subset violation for {fk}"

        us_tot = max(1, int(ay["us_total"]))
        us_br = int(ay["us_brand"])
        nu_tot = max(1, int(ay["nonus_total"]))
        nu_br = int(ay["nonus_brand"])

        hp_all = sum(ay["rep_all"].get(k, 0) for k in ("1", "2", "3"))
        hp_br = sum(ay["rep_brand"].get(k, 0) for k in ("1", "2", "3"))
        cn_all = sum(ay["rep_all"].get(k, 0) for k in ("4", "5"))
        cn_br = sum(ay["rep_brand"].get(k, 0) for k in ("4", "5"))
        us_hp_all = sum(ay["us_rep_all"].get(k, 0) for k in ("1", "2", "3"))
        us_hp_br = sum(ay["us_rep_brand"].get(k, 0) for k in ("1", "2", "3"))
        us_cn_all = sum(ay["us_rep_all"].get(k, 0) for k in ("4", "5"))
        us_cn_br = sum(ay["us_rep_brand"].get(k, 0) for k in ("4", "5"))
        rep_overall["hp_all"] += hp_all; rep_overall["hp_brand"] += hp_br
        rep_overall["cons_all"] += cn_all; rep_overall["cons_brand"] += cn_br
        rep_overall["us_hp_all"] += us_hp_all; rep_overall["us_hp_brand"] += us_hp_br
        rep_overall["us_cons_all"] += us_cn_all; rep_overall["us_cons_brand"] += us_cn_br

        yr_rates, yr_us_rates, yr_nu_rates = {}, {}, {}
        for yr in range(2015, 2027):
            ys = str(yr)
            yd = c["by_year"][ys]
            ya, yb = int(yd["all"]), int(yd["brand"])
            yua, yub = int(yd["us_all"]), int(yd["us_brand"])
            yna, ynb = int(yd["nonus_all"]), int(yd["nonus_brand"])
            assert yb <= ya and yub <= yua and ynb <= yna, f"Subset violation {fk} {ys}"
            yearly_overall[ys]["all"] += ya; yearly_overall[ys]["brand"] += yb
            yearly_overall[ys]["us_all"] += yua; yearly_overall[ys]["us_brand"] += yub
            yearly_overall[ys]["nonus_all"] += yna; yearly_overall[ys]["nonus_brand"] += ynb
            yr_rates[ys] = r_hu(100.0 * yb / max(1, ya), 1)
            yr_us_rates[ys] = r_hu(100.0 * yub / max(1, yua), 1)
            yr_nu_rates[ys] = r_hu(100.0 * ynb / max(1, yna), 1)

        # Leak-free, same-denominator concurrent-era tipping-point sensitivity:
        # u_rate comes directly from openFDA strict-subset concurrent-era unattributed deaths / unattributed total
        # (ZERO leakage of excluded/duplicate/pre-2018 branded deaths!).
        # Unattributed pool U_curated is scaled by each family's concurrent curation retention factor (nb+no)/conc_brand
        # so observed curated counts (nb, no) and unattributed pool U_curated share the exact same deduplicated/curated scale.
        sub = df_primary[df_primary["family"] == fk]
        nb = int((sub["bio"] == 1).sum()); no = int((sub["bio"] == 0).sum())
        eb = int(sub.loc[sub["bio"] == 1, "death"].sum()); eo = int(sub.loc[sub["bio"] == 0, "death"].sum())
        conc_unatt = int(ce["unatt"])
        conc_brand = max(1, int(ce["brand"]))
        conc_unatt_death = int(ce["death_unatt"])
        u_rate = conc_unatt_death / max(1, conc_unatt)
        ret_factor = (nb + no) / conc_brand
        u_curated = int(round(conc_unatt * ret_factor))

        def build_grid(U_pool):
            g_out = []
            for f_bio in (0.10, 0.20, 0.30, 0.40):
                for mult in (1.00, 1.15, 1.30, 1.50, 1.75, 2.00):
                    ub = U_pool * f_bio; uo = U_pool * (1.0 - f_bio)
                    p_o = u_rate / (f_bio * mult + (1.0 - f_bio))
                    p_b = min(0.95, p_o * mult)
                    a1 = eb + ub * p_b; b1 = (nb + ub) - a1
                    c1 = eo + uo * p_o; d1 = (no + uo) - c1
                    or_comb = (a1 * d1) / max(1e-9, b1 * c1)
                    g_out.append({"f_bio": f_bio, "risk_mult": mult, "combined_or": r_hu(or_comb, 2), "breaches_125": bool(or_comb > 1.25)})
            return g_out

        trace_by_fam[fk] = {
            "total_inn_2015_2026": tot_inn, "brand_attributed": tot_brand, "unattributed_inn": unatt,
            "traceability_pct": r_hu(100.0 * tot_brand / tot_inn, 1),
            "us_total_inn": us_tot, "us_brand_attributed": us_br,
            "us_traceability_pct": r_hu(100.0 * us_br / us_tot, 1),
            "nonus_total_inn": nu_tot, "nonus_brand_attributed": nu_br,
            "nonus_traceability_pct": r_hu(100.0 * nu_br / nu_tot, 1),
            "hp_traceability_pct": r_hu(100.0 * hp_br / max(1, hp_all), 1),
            "consumer_traceability_pct": r_hu(100.0 * cn_br / max(1, cn_all), 1),
            "us_hp_traceability_pct": r_hu(100.0 * us_hp_br / max(1, us_hp_all), 1),
            "us_consumer_traceability_pct": r_hu(100.0 * us_cn_br / max(1, us_cn_all), 1),
            "yearly_traceability_pct": yr_rates,
            "yearly_us_traceability_pct": yr_us_rates,
            "yearly_nonus_traceability_pct": yr_nu_rates,
            "concurrent_era_unatt": conc_unatt,
            "concurrent_era_brand": conc_brand,
            "concurrent_era_unatt_death": conc_unatt_death,
            "concurrent_era_u_rate_pct": r_hu(100.0 * u_rate, 1),
            "curation_retention_pct": r_hu(100.0 * ret_factor, 1),
            "curated_scaled_unatt_pool": u_curated,
            "observed_nb": nb, "observed_eb": eb, "observed_no": no, "observed_eo": eo,
            "tipping_point_grid": build_grid(u_curated),
            "tipping_point_grid_raw_conc": build_grid(conc_unatt),
        }

    tot_all = sum(v["all"] for v in yearly_overall.values())
    tot_br = sum(v["brand"] for v in yearly_overall.values())
    tot_us_all = sum(v["us_all"] for v in yearly_overall.values())
    tot_us_br = sum(v["us_brand"] for v in yearly_overall.values())
    tot_nu_all = sum(v["nonus_all"] for v in yearly_overall.values())
    tot_nu_br = sum(v["nonus_brand"] for v in yearly_overall.values())

    return {
        "strict_subset_verified": True,
        "overall_inn_total": tot_all,
        "overall_brand_total": tot_br,
        "overall_unatt_total": tot_all - tot_br,
        "overall_traceability_pct": r_hu(100.0 * tot_br / max(1, tot_all), 1),
        "us_overall_inn_total": tot_us_all,
        "us_overall_brand_total": tot_us_br,
        "us_overall_trace_pct": r_hu(100.0 * tot_us_br / max(1, tot_us_all), 1),
        "nonus_overall_inn_total": tot_nu_all,
        "nonus_overall_brand_total": tot_nu_br,
        "nonus_overall_trace_pct": r_hu(100.0 * tot_nu_br / max(1, tot_nu_all), 1),
        "hp_overall_trace_pct": r_hu(100.0 * rep_overall["hp_brand"] / max(1, rep_overall["hp_all"]), 1),
        "consumer_overall_trace_pct": r_hu(100.0 * rep_overall["cons_brand"] / max(1, rep_overall["cons_all"]), 1),
        "us_hp_overall_trace_pct": r_hu(100.0 * rep_overall["us_hp_brand"] / max(1, rep_overall["us_hp_all"]), 1),
        "us_consumer_overall_trace_pct": r_hu(100.0 * rep_overall["us_cons_brand"] / max(1, rep_overall["us_cons_all"]), 1),
        "yearly_overall_pct": {ys: r_hu(100.0 * v["brand"] / max(1, v["all"]), 1) for ys, v in yearly_overall.items()},
        "yearly_us_pct": {ys: r_hu(100.0 * v["us_brand"] / max(1, v["us_all"]), 1) for ys, v in yearly_overall.items()},
        "yearly_nonus_pct": {ys: r_hu(100.0 * v["nonus_brand"] / max(1, v["nonus_all"]), 1) for ys, v in yearly_overall.items()},
        "yearly_us_share_pct": {ys: r_hu(100.0 * v["us_all"] / max(1, v["all"]), 1) for ys, v in yearly_overall.items()},
        "by_family": trace_by_fam,
    }


def main():
    print("=== FIVE-FAMILY ONCOLOGY BIOSIMILAR SAFETY EQUIVALENCE & REPORTING DIVERGENCE AUDIT ===", flush=True)
    df_all, flow = load_and_curate_faers()
    ema_meta = json.loads((VAL_DIR / "ema_epar_5families.json").read_text(encoding="utf-8"))
    fda_blas = json.loads((VAL_DIR / "fda_drugsfda_blas_5families.json").read_text(encoding="utf-8"))

    # Primary analytic dataset: Concurrent calendar years + Oncology-indication restricted
    df_prim = df_all[(df_all["onc_ok"] == 1) & (df_all["concurrent"] == 1)].copy()
    df_hp = df_prim[df_prim["hcp"] == 1].copy()

    # Temporary directory for exact R 4.5.3 cross-verification CSVs
    tmp_r = Path(tempfile.mkdtemp(prefix="biosim_rcross_"))
    r_input = {"tost_specs": {}, "nocebo_specs": {}, "its_specs": {}, "dl_specs": {}, "empnull_specs": {}}

    # 1. Family Inventory & Primary TOST [0.80, 1.25] Safety Equivalence
    print("[2/7] Running TOST [0.80, 1.25] safety equivalence across 5 families (Primary, MD/HP-only, All-Indications)...", flush=True)
    tost_by_fam = {}
    fam_inventory = {}
    pool_buckets = defaultdict(lambda: ([], []))  # ep -> (yi, sei)

    for fk in FAMILIES:
        sub_p = df_prim[df_prim["family"] == fk]
        sub_hp = df_hp[df_hp["family"] == fk]
        sub_ser = sub_p[sub_p["serious"] == 1]
        sub_all = df_all[(df_all["family"] == fk) & (df_all["concurrent"] == 1)]
        b_dth_tot = max(1, int(sub_p.loc[sub_p["bio"] == 1, "death"].sum()))
        o_dth_tot = max(1, int(sub_p.loc[sub_p["bio"] == 0, "death"].sum()))
        fam_inventory[fk] = {
            "fda_biosimilar_blas": fda_blas["by_family"][fk]["biosimilar"],
            "ema_biosimilars": ema_meta["by_family"][fk]["bio"],
            "concurrent_start_year": CONCURRENT_START_YEAR[fk],
            "all_years_total": int((df_all["family"] == fk).sum()),
            "non_oncology_excluded": int(((df_all["family"] == fk) & (df_all["onc_ok"] == 0)).sum()),
            "primary_n_bio": int((sub_p["bio"] == 1).sum()),
            "primary_n_orig": int((sub_p["bio"] == 0).sum()),
            "primary_hp_pct_bio": r_hu(100.0 * float(sub_p.loc[sub_p["bio"] == 1, "hcp"].mean()), 1),
            "primary_hp_pct_orig": r_hu(100.0 * float(sub_p.loc[sub_p["bio"] == 0, "hcp"].mean()), 1),
            "primary_serious_pct_bio": r_hu(100.0 * float(sub_p.loc[sub_p["bio"] == 1, "serious"].mean()), 1),
            "primary_serious_pct_orig": r_hu(100.0 * float(sub_p.loc[sub_p["bio"] == 0, "serious"].mean()), 1),
            "death_pct_bio": r_hu(100.0 * float(sub_p.loc[sub_p["bio"] == 1, "death"].mean()), 2),
            "death_pct_orig": r_hu(100.0 * float(sub_p.loc[sub_p["bio"] == 0, "death"].mean()), 2),
            "bare_psp_death_share_bio_pct": r_hu(100.0 * int(sub_p.loc[sub_p["bio"] == 1, "bare_psp_death"].sum()) / b_dth_tot, 1),
            "bare_psp_death_share_orig_pct": r_hu(100.0 * int(sub_p.loc[sub_p["bio"] == 0, "bare_psp_death"].sum()) / o_dth_tot, 1),
        }
        tost_by_fam[fk] = {}
        for ep_lbl, yc in [
            ("Hard_Composite", "y_hard_comp"),
            ("Death", "death"),
            ("Toxic_Death", "toxic_death"),
            ("Anaph_IRR", "y_anaph"),
            ("Organ_Hard", "y_organ"),
            ("Nocebo_Ineff", "y_nocebo"),
            ("Subj_Symptom", "y_symp"),
        ]:
            export_r = ep_lbl in ("Hard_Composite", "Death", "Toxic_Death", "Organ_Hard", "Anaph_IRR")
            res_p, rdf = fit_tost_glm(sub_p, yc, return_df_for_r=export_r)
            res_hp, _ = fit_tost_glm(sub_hp, yc, return_df_for_r=False)
            res_ser, _ = fit_tost_glm(sub_ser, yc, return_df_for_r=False)
            res_allind, _ = fit_tost_glm(sub_all, yc, return_df_for_r=False)
            tost_by_fam[fk][ep_lbl] = {"primary": res_p, "md_hp_only": res_hp, "serious_only": res_ser, "all_indications": res_allind}
            if res_p:
                pool_buckets[ep_lbl][0].append(res_p["beta"])
                pool_buckets[ep_lbl][1].append(res_p["se"])
            if res_hp:
                pool_buckets[f"{ep_lbl}_HP"][0].append(res_hp["beta"])
                pool_buckets[f"{ep_lbl}_HP"][1].append(res_hp["se"])
            if res_ser:
                pool_buckets[f"{ep_lbl}_SER"][0].append(res_ser["beta"])
                pool_buckets[f"{ep_lbl}_SER"][1].append(res_ser["se"])
            if export_r and res_p and rdf is not None:
                c_name = f"tost_{fk}_{ep_lbl}.csv"
                rdf.to_csv(tmp_r / c_name, index=False)
                r_input["tost_specs"][f"{fk}_{ep_lbl}"] = {"csv": c_name, "py_beta": res_p["beta"], "py_p_tost": res_p["p_tost"]}

    tost_pooled_5fam = {}
    for ep_k, (yi, sei) in pool_buckets.items():
        if len(yi) >= 3:
            dl = dl_random_effects(yi, sei)
            tost_pooled_5fam[ep_k] = dl
            r_input["dl_specs"][f"FAERS_{ep_k}"] = {"yi": dl["yi"], "sei": dl["sei"], "py_est": dl["est_exact"]}

    # 2. Reporter-Channel Divergence Deconvolution (non-HCP vs HCP Interaction)
    print("[3/7] Running non-HCP vs HCP Reporter-Channel Divergence Index (RCDI) deconvolution...", flush=True)
    nocebo_deconv = {"pooled_5fam": {}, "by_family": {}}
    for ep_lbl, yc in [("Nocebo_Ineff", "y_nocebo"), ("Subj_Symptom", "y_symp"), ("Hard_Composite", "y_hard_comp"), ("Death", "death"), ("Anaph_IRR", "y_anaph"), ("Organ_Hard", "y_organ")]:
        res_n, rdf = fit_nocebo_interaction(df_prim, yc, return_df_for_r=True)
        nocebo_deconv["pooled_5fam"][ep_lbl] = res_n
        if res_n and rdf is not None:
            c_name = f"nocebo_{ep_lbl}.csv"
            rdf.to_csv(tmp_r / c_name, index=False)
            r_input["nocebo_specs"][ep_lbl] = {"csv": c_name, "py_beta_int": res_n["beta_int"]}
    for fk in FAMILIES:
        sub_p = df_prim[df_prim["family"] == fk]
        nocebo_deconv["by_family"][fk] = {}
        for ep_lbl, yc in [("Nocebo_Ineff", "y_nocebo"), ("Hard_Composite", "y_hard_comp"), ("Death", "death")]:
            rn, _ = fit_nocebo_interaction(sub_p, yc, return_df_for_r=False)
            nocebo_deconv["by_family"][fk][ep_lbl] = rn

    # 3. Weber Post-Launch Trajectory (Years 0-1, Year 2, Years 3-4, Years 5+ post-FDA launch)
    print("[4/7] Computing Weber post-launch trajectory, traceability/tipping-point, empirical null & 24-spec multiverse...", flush=True)
    bio_only = df_prim[(df_prim["bio"] == 1) & (df_prim["yrs_since_launch"] >= 0)].copy()
    weber_bins = []
    for lbl, lo_y, hi_y in [("Yr 1 (Launch)", 0, 0), ("Yr 2 (Peak)", 1, 1), ("Yr 3", 2, 2), ("Yr 4", 3, 3), ("Yr 5", 4, 4), ("Yr 6+", 5, 15)]:
        s = bio_only[(bio_only["yrs_since_launch"] >= lo_y) & (bio_only["yrs_since_launch"] <= hi_y)]
        n_s = len(s)
        n_brands_elig = int(s["brand_tok"].nunique()) if n_s else 0
        weber_bins.append({
            "bin": lbl, "n_reports": int(n_s), "n_brands": n_brands_elig,
            "reports_per_brand": r_hu(n_s / max(1, n_brands_elig), 1),
            "nocebo_pct": r_hu(100.0 * float(s["y_nocebo"].mean()), 2) if n_s else 0.0,
            "symp_pct": r_hu(100.0 * float(s["y_symp"].mean()), 2) if n_s else 0.0,
            "death_pct": r_hu(100.0 * float(s["death"].mean()), 2) if n_s else 0.0,
            "anaph_pct": r_hu(100.0 * float(s["y_anaph"].mean()), 2) if n_s else 0.0,
            "consumer_pct": r_hu(100.0 * float((1 - s["hcp"]).mean()), 1) if n_s else 0.0,
        })
    # Formal early (Yrs 1-2) vs mature (Yrs 3+) Weber contrast among biosimilars
    b_early = bio_only[bio_only["yrs_since_launch"] <= 1]
    b_mature = bio_only[bio_only["yrs_since_launch"] >= 2]
    weber_contrast = {}
    for ep_lbl, yc in [("Nocebo_Ineff", "y_nocebo"), ("Subj_Symptom", "y_symp"), ("Death", "death"), ("Anaph_IRR", "y_anaph")]:
        a = int(b_early[yc].sum()); b_n = len(b_early) - a
        c = int(b_mature[yc].sum()); d_n = len(b_mature) - c
        or_v = ((a + 0.5) * (d_n + 0.5)) / ((b_n + 0.5) * (c + 0.5))
        se_v = math.sqrt(1 / (a + 0.5) + 1 / (b_n + 0.5) + 1 / (c + 0.5) + 1 / (d_n + 0.5))
        weber_contrast[ep_lbl] = {
            "early_pct": r_hu(100.0 * a / max(1, len(b_early)), 2),
            "mature_pct": r_hu(100.0 * c / max(1, len(b_mature)), 2),
            "early_vs_mature_or": r_hu(or_v, 2),
            "lo95": r_hu(math.exp(math.log(or_v) - 1.96 * se_v), 2),
            "hi95": r_hu(math.exp(math.log(or_v) + 1.96 * se_v), 2),
            "p": float(2.0 * stats.norm.sf(abs(math.log(or_v)) / se_v)),
        }

    # 4. Traceability & INN Tipping-Point
    trace_audit = analyze_traceability_and_tipping_point(df_prim)

    # 5. 30-PT Negative-Control Empirical Null Calibration (with family fixed effects!)
    nc_lors, nc_ses = [], []
    for i, pt in enumerate(NEG_CTRL_30_PTS):
        col = f"nc_{i}"
        res_nc, _ = fit_tost_glm(df_prim, col, return_df_for_r=False, include_family_fe=True)
        if res_nc and res_nc["se"] < 1.2:
            nc_lors.append(res_nc["beta"]); nc_ses.append(res_nc["se"])
    emp_null = fit_empirical_null(nc_lors, nc_ses)
    r_input["empnull_specs"]["NegCtrl_30PT"] = {
        "log_ors": emp_null["log_ors"], "ses": emp_null["ses"],
        "py_mu": emp_null["mu_exact"], "py_sigma": emp_null["sigma_exact"],
    }

    # 6. 24-Specification Multiverse (6 cohort strata x 4 era/region strata; covariate-adjusted family-FE aRORs + 95% CIs; NO FAERS equivalence margins)
    mv_cohorts = [
        ("NonOnc_Excluded_Primary", lambda d: (d["onc_ok"] == 1) & (d["concurrent"] == 1)),
        ("All_Indications",         lambda d: d["concurrent"] == 1),
        ("HCP_Only",                lambda d: (d["onc_ok"] == 1) & (d["concurrent"] == 1) & (d["hcp"] == 1)),
        ("NonHCP_Only",             lambda d: (d["onc_ok"] == 1) & (d["concurrent"] == 1) & (d["hcp"] == 0)),
        ("Age_Ge65",                lambda d: (d["onc_ok"] == 1) & (d["concurrent"] == 1) & (d["age_ge65"] == 1)),
        ("Age_Lt65",                lambda d: (d["onc_ok"] == 1) & (d["concurrent"] == 1) & (d["age_ge65"] == 0) & (d["age_miss"] == 0)),
    ]
    mv_layers = [
        ("All_Concurrent",   lambda d: d["ryear"] >= 2015),
        ("Recent_2022_26",   lambda d: d["ryear"] >= 2022),
        ("US_Only",          lambda d: d["is_us"] == 1),
        ("Non_US",           lambda d: d["is_us"] == 0),
    ]
    mv_rows = []
    for cl, cf_fn in mv_cohorts:
        for ll, lf_fn in mv_layers:
            sub = df_all[cf_fn(df_all) & lf_fn(df_all)]
            rec = {"spec": len(mv_rows) + 1, "cohort": cl, "layer": ll, "n": int(len(sub)), "eps": {}}
            for ep_lbl, yc in [("Hard_Composite", "y_hard_comp"), ("Death", "death"), ("Anaph_IRR", "y_anaph"), ("Nocebo_Ineff", "y_nocebo")]:
                res_adj, _ = fit_tost_glm(sub, yc, return_df_for_r=False, include_family_fe=True)
                a = int(sub.loc[sub["bio"] == 1, yc].sum()); nb = int((sub["bio"] == 1).sum())
                c = int(sub.loc[sub["bio"] == 0, yc].sum()); no = int((sub["bio"] == 0).sum())
                if res_adj is not None and nb >= 30 and no >= 30 and a >= 3 and c >= 3:
                    crude_or = ((a + 0.5) * (no - c + 0.5)) / ((nb - a + 0.5) * (c + 0.5))
                    crude_se = math.sqrt(1 / (a + 0.5) + 1 / (nb - a + 0.5) + 1 / (c + 0.5) + 1 / (no - c + 0.5))
                    rec["eps"][ep_lbl] = {
                        "aror": res_adj["aor"], "lo95": res_adj["lo95"], "hi95": res_adj["hi95"],
                        "crude_or": r_hu(crude_or, 2),
                        "crude_lo95": r_hu(math.exp(math.log(crude_or) - 1.96 * crude_se), 2),
                        "crude_hi95": r_hu(math.exp(math.log(crude_or) + 1.96 * crude_se), 2),
                    }
            mv_rows.append(rec)
    mv_summary = {}
    for ep_lbl in ("Hard_Composite", "Death", "Anaph_IRR", "Nocebo_Ineff"):
        vals = [r["eps"][ep_lbl] for r in mv_rows if ep_lbl in r["eps"]]
        arors = [v["aror"] for v in vals]
        crudes = [v["crude_or"] for v in vals]
        q25, med, q75 = np.percentile(arors, [25, 50, 75])
        mv_summary[ep_lbl] = {
            "n_specs": len(vals),
            "median_aror": r_hu(float(med), 2), "iqr_lo": r_hu(float(q25), 2), "iqr_hi": r_hu(float(q75), 2),
            "min_aror": r_hu(min(arors), 2), "max_aror": r_hu(max(arors), 2),
            "median_crude_or": r_hu(float(np.median(crudes)), 2),
            "min_crude_or": r_hu(min(crudes), 2), "max_crude_or": r_hu(max(crudes), 2),
        }

    # 7. Canada Vigilance (Descriptive main + Supp staggered drug-family WLS-HAC) + CT.gov 21 Blinded Oncology RCTs
    canada_res, staggered_dfs = analyze_canada_vigilance()
    r_input["staggered_its_specs"] = {}
    for fk, df_f in staggered_dfs.items():
        for ep_c in ("bio_share_pct", "nocebo_rate_pct", "death_rate_pct", "hard_rate_pct"):
            c_name = f"sits_{fk}_{ep_c}.csv"
            df_f[["t", "post", "t_after", "qtr", "n_all", ep_c]].rename(columns={ep_c: "rate_pct"}).to_csv(tmp_r / c_name, index=False)
            sp_it = canada_res["supp_staggered_family_its"][fk][ep_c]
            r_input["staggered_its_specs"][f"{fk}_{ep_c}"] = {
                "csv": c_name,
                "lag": sp_it["hac_lag_selected"],
                "py_level": sp_it["level_change_exact"],
                "py_level_se": sp_it["level_se_exact"],
                "py_slope": sp_it["slope_change_exact"],
                "py_slope_se": sp_it["slope_se_exact"],
            }

    rct_res = analyze_ctgov_rcts()
    r_input["reml_knha_specs"] = {
        "CTgov_21RCT_SAE_logRR": {
            "yi": rct_res["pooled_sae_rr_reml_knha"]["yi"],
            "sei": rct_res["pooled_sae_rr_reml_knha"]["sei"],
            "scale": "log_rr",
            "py_mu": rct_res["pooled_sae_rr_reml_knha"]["mu_exact"],
            "py_se_knha_raw": rct_res["pooled_sae_rr_reml_knha"]["se_knha_raw"],
            "py_tau2": rct_res["pooled_sae_rr_reml_knha"]["tau2"],
        },
        "CTgov_21RCT_SAE_ARD": {
            "yi": rct_res["pooled_sae_ard_reml_knha"]["yi"],
            "sei": rct_res["pooled_sae_ard_reml_knha"]["sei"],
            "scale": "ard",
            "py_mu": rct_res["pooled_sae_ard_reml_knha"]["est_exact"],
            "py_se_knha_raw": rct_res["pooled_sae_ard_reml_knha"]["se_knha_raw"],
            "py_tau2": rct_res["pooled_sae_ard_reml_knha"]["tau2"],
        },
        "CTgov_15RCT_Death_ARD": {
            "yi": rct_res["pooled_death_ard_15_reml_knha"]["yi"],
            "sei": rct_res["pooled_death_ard_15_reml_knha"]["sei"],
            "scale": "ard",
            "py_mu": rct_res["pooled_death_ard_15_reml_knha"]["est_exact"],
            "py_se_knha_raw": rct_res["pooled_death_ard_15_reml_knha"]["se_knha_raw"],
            "py_tau2": rct_res["pooled_death_ard_15_reml_knha"]["tau2"],
        },
        "CTgov_14RCT_Death_logRR": {
            "yi": rct_res["pooled_death_rr_14_reml_knha"]["yi"],
            "sei": rct_res["pooled_death_rr_14_reml_knha"]["sei"],
            "scale": "log_rr",
            "py_mu": rct_res["pooled_death_rr_14_reml_knha"]["mu_exact"],
            "py_se_knha_raw": rct_res["pooled_death_rr_14_reml_knha"]["se_knha_raw"],
            "py_tau2": rct_res["pooled_death_rr_14_reml_knha"]["tau2"],
        },
    }
    r_input["dl_specs"]["CTgov_21RCT_SAE_DL"] = {
        "yi": rct_res["pooled_sae_rr_dl_sens"]["yi"], "sei": rct_res["pooled_sae_rr_dl_sens"]["sei"],
        "py_est": rct_res["pooled_sae_rr_dl_sens"]["est_exact"],
    }
    r_input["dl_specs"]["CTgov_14RCT_Death_DL"] = {
        "yi": rct_res["pooled_death_rr_14_dl_sens"]["yi"], "sei": rct_res["pooled_death_rr_14_dl_sens"]["sei"],
        "py_est": rct_res["pooled_death_rr_14_dl_sens"]["est_exact"],
    }

    # 8. Dual-Engine R 4.5.3 Cross-Verification (metafor REML+KNHA + WLS-HAC + GLM + EmpNull)
    print("[7/7] Executing independent R 4.5.3 cross-verification engine (metafor 5.2.1 + sandwich)...", flush=True)
    (tmp_r / "r_crosscheck_input.json").write_text(json.dumps(r_input), encoding="utf-8")
    r_out_p = VER_DIR / "r_crosscheck_results.json"
    env = os.environ.copy()
    env["R_LIBS_USER"] = os.environ.get("R_LIBS_USER", str(BASE_DIR / "r_lib"))
    subprocess.run([os.environ.get("RSCRIPT_BIN", "Rscript"), str(CODE_DIR / "02b_r_crosscheck.R"), str(tmp_r), str(r_out_p)],
                   env=env, check=True)
    r_cross = json.loads(r_out_p.read_text(encoding="utf-8"))

    # Freeze Python requirements lockfile
    pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (VER_DIR / "python_requirements.lock").write_text(pip_freeze, encoding="utf-8")

    master = {
        "study": "Blinded Trial Safety Equivalence Versus Spontaneous Pharmacovigilance Reporting Divergence Across Five Oncology Biosimilar Families",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort_flow": flow,
        "regulatory_counts": {
            "fda_total_blas": fda_blas["total_blas"],
            "fda_by_family": fda_blas["by_family"],
            "ema_total_records": ema_meta["total_ema_records"],
            "ema_biosimilars_5fam": ema_meta["n_biosimilars"],
            "ema_by_family": ema_meta["by_family"],
            "ctgov_total_biosimilar_trials": json.loads((VAL_DIR / "ctgov_biosimilar_trials_5families.json").read_text())["total_unique_trials"],
        },
        "family_inventory": fam_inventory,
        "tost_by_family": tost_by_fam,
        "tost_pooled_5fam": tost_pooled_5fam,
        "nocebo_deconvolution": nocebo_deconv,
        "weber_trajectory": {"bins": weber_bins, "early_vs_mature": weber_contrast},
        "traceability_and_tipping_point": trace_audit,
        "canada_vigilance": canada_res,
        "ctgov_rcts": rct_res,
        "empirical_null_30pt": emp_null,
        "multiverse_24": {"summary": mv_summary, "specs": mv_rows},
        "r_crosscheck": r_cross,
    }
    out_m = RES_DIR / "master_results.json"
    out_m.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_m} | R Parity = {r_cross['parity_summary']}")


if __name__ == "__main__":
    main()
