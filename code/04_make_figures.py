#!/usr/bin/env python3
"""
Pure Vector PDF Figure Generator (Figures 1-3 and Supplementary Figures S1-S3)
Strict 3F+2T main layout (Figure_1..Figure_3) + 3 sequentially ordered Supplementary Figures (Figure_S1..Figure_S3).
170.00 mm width, TrueType vector PDF (Type 3 = 0), zero background gridlines, <2.5 MB, min font >= 6.0 pt.
"""
import json
import re
import shutil
import subprocess
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
RES_PATH = REPO_DIR / "results" / "master_results.json"
FIG_DIR = REPO_DIR / "figures"
PREV_DIR = FIG_DIR / "previews"
for d in (FIG_DIR, PREV_DIR):
    d.mkdir(parents=True, exist_ok=True)

RES = json.loads(RES_PATH.read_text(encoding="utf-8"))

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})

MM = 1.0 / 25.4
W_IN = 170.0 * MM

C_NAVY   = "#00468B"
C_TEAL   = "#0099B4"
C_GREEN  = "#009E73"
C_ORANGE = "#E69F00"
C_VERM   = "#D55E00"
C_RED    = "#AD002A"
C_PURPLE = "#6A3D9A"
C_SLATE  = "#4A5568"
C_EQ_BG  = "#E6F4EA"

FAMS = ["trastuzumab", "bevacizumab", "rituximab", "pegfilgrastim", "filgrastim"]
FAM_LBL = {
    "trastuzumab": "Trastuzumab",
    "bevacizumab": "Bevacizumab",
    "rituximab": "Rituximab",
    "pegfilgrastim": "Pegfilgrastim",
    "filgrastim": "Filgrastim",
}
FAM_COL = {
    "trastuzumab": C_NAVY,
    "bevacizumab": C_TEAL,
    "rituximab": C_VERM,
    "pegfilgrastim": C_GREEN,
    "filgrastim": C_PURPLE,
}


def save_fig(fig, stem, is_main=True):
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    plt.close(fig)
    png_prefix = PREV_DIR / stem
    subprocess.run(["/opt/homebrew/bin/pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(png_prefix)], check=True)
    if is_main:
        shutil.copy2(pdf_path, SUB_FIG_DIR / f"{stem}.pdf")
    print(f"  [SAVED] {pdf_path.name} ({pdf_path.stat().st_size:,} B)")


def panel_tag(fig, x, y, txt):
    fig.text(x, y, txt, fontsize=10.5, fontweight="bold", ha="left", va="top", color="#000000")


def clean_log_x(ax, ticks, labels):
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.tick_params(axis="x", which="minor", length=2.0)


# ==============================================================================
# FIGURE 1: 21 Blinded Oncology Phase III RCT Safety Equivalence (REML+KNHA)
# ==============================================================================
def make_figure_1():
    H_IN = 116.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.175, right=0.825, top=0.88, bottom=0.145, wspace=0.52)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.012, 0.975, "A")
    panel_tag(fig, 0.515, 0.975, "B")

    rct = RES["ctgov_rcts"]
    dth_a = rct["deaths_audit"]

    rows = [
        ("Trastuzumab\n(k=7, N=3,895)", rct["by_family"]["trastuzumab"]["reml_knha_sae_rr"], rct["by_family"]["trastuzumab"]["reml_knha_sae_ard"], C_NAVY, False),
        ("Bevacizumab\n(k=6, N=3,758)", rct["by_family"]["bevacizumab"]["reml_knha_sae_rr"], rct["by_family"]["bevacizumab"]["reml_knha_sae_ard"], C_TEAL, False),
        ("Rituximab\n(k=5, N=1,672)", rct["by_family"]["rituximab"]["reml_knha_sae_rr"], rct["by_family"]["rituximab"]["reml_knha_sae_ard"], C_VERM, False),
        ("Pegfilgrastim\n(k=2, N=624)", rct["by_family"]["pegfilgrastim"]["reml_knha_sae_rr"], rct["by_family"]["pegfilgrastim"]["reml_knha_sae_ard"], C_GREEN, False),
        ("Filgrastim\n(k=1, N=105)", rct["by_family"]["filgrastim"]["reml_knha_sae_rr"], rct["by_family"]["filgrastim"]["reml_knha_sae_ard"], C_PURPLE, False),
        (f"Pooled SAE\n(k=21, N={rct['total_patients']:,})", rct["pooled_sae_rr_reml_knha"], rct["pooled_sae_ard_reml_knha"], "#000000", True),
        (f"Audited Mortality\n(k=14 RR, N=7,479;\nk=15 ARD, N={dth_a['deaths_num_at_risk_total']:,})", rct["pooled_death_rr_14_reml_knha"], rct["pooled_death_ard_15_reml_knha"], C_RED, True),
    ]
    ys = np.arange(len(rows))[::-1]

    # Panel A: Log RR with [0.80, 1.25] equivalence zone & directional truncation arrows
    xmin_a, xmax_a = 0.34, 3.25
    ax_a.axvspan(0.80, 1.25, color=C_EQ_BG, alpha=0.85, zorder=0)
    ax_a.axvline(1.0, color="#222222", lw=0.8, ls="--", zorder=1)
    ax_a.axvline(0.80, color=C_GREEN, lw=0.6, ls=":", zorder=1)
    ax_a.axvline(1.25, color=C_GREEN, lw=0.6, ls=":", zorder=1)
    ax_a.axhline(1.5, color="#888888", lw=0.6, ls="-", zorder=1)

    for y, (lbl, rr, ard, col, is_pool) in zip(ys, rows):
        lo95_c, hi95_c = max(xmin_a, rr["lo95"]), min(xmax_a, rr["hi95"])
        lo90_c, hi90_c = max(xmin_a, rr["lo90"]), min(xmax_a, rr["hi90"])
        est = rr["est"]
        ax_a.plot([lo95_c, hi95_c], [y, y], color=col, lw=1.0, alpha=0.65, zorder=2)
        ax_a.plot([lo90_c, hi90_c], [y, y], color=col, lw=2.6 if is_pool else 2.0, zorder=3)
        if rr["lo95"] < xmin_a:
            ax_a.scatter([xmin_a * 1.03], [y], color=col, marker="<", s=18, zorder=5)
        if rr["hi95"] > xmax_a:
            ax_a.scatter([xmax_a * 0.97], [y], color=col, marker=">", s=18, zorder=5)
        mk = "D" if is_pool else "o"
        ax_a.scatter([est], [y], color=col, s=36 if is_pool else 26, marker=mk, zorder=4, edgecolors="white", linewidths=0.5)
        txt = f"{est:.2f} [{rr['lo90']:.2f}–{rr['hi90']:.2f}]"
        ax_a.text(3.55, y, txt, va="center", ha="left", fontsize=6.4, fontweight="bold" if is_pool else "normal", color=col, clip_on=False)

    clean_log_x(ax_a, [0.4, 0.8, 1.0, 1.25, 2.0, 3.0], ["0.4", "0.8", "1.0", "1.25", "2.0", "3.0"])
    ax_a.set_xticklabels(["0.4", "0.8", "1.0", "1.25", "2.0", "3.0"], fontsize=6.4)
    ax_a.set_xlim(0.32, 3.40)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    ax_a.set_xlabel("Relative Risk (90% thick, 95% thin CI; REML+KNHA)", fontsize=7.1)
    ax_a.set_title("Relative Risk (Margin 0.80–1.25)", fontsize=8.0, fontweight="bold", pad=8)

    # Panel B: ARD (pp) with +/-3.0 pp equivalence zone & directional truncation arrows
    xmin_b, xmax_b = -9.2, 9.2
    ax_b.axvspan(-3.0, 3.0, color=C_EQ_BG, alpha=0.85, zorder=0)
    ax_b.axvline(0.0, color="#222222", lw=0.8, ls="--", zorder=1)
    ax_b.axvline(-3.0, color=C_GREEN, lw=0.6, ls=":", zorder=1)
    ax_b.axvline(3.0, color=C_GREEN, lw=0.6, ls=":", zorder=1)
    ax_b.axhline(1.5, color="#888888", lw=0.6, ls="-", zorder=1)

    for y, (lbl, rr, ard, col, is_pool) in zip(ys, rows):
        lo95_c, hi95_c = max(xmin_b, ard["lo95_pp"]), min(xmax_b, ard["hi95_pp"])
        lo90_c, hi90_c = max(xmin_b, ard["lo90_pp"]), min(xmax_b, ard["hi90_pp"])
        est = ard["est_pp"]
        ax_b.plot([lo95_c, hi95_c], [y, y], color=col, lw=1.0, alpha=0.65, zorder=2)
        ax_b.plot([lo90_c, hi90_c], [y, y], color=col, lw=2.6 if is_pool else 2.0, zorder=3)
        if ard["lo95_pp"] < xmin_b:
            ax_b.scatter([xmin_b + 0.35], [y], color=col, marker="<", s=18, zorder=5)
        if ard["hi95_pp"] > xmax_b:
            ax_b.scatter([xmax_b - 0.35], [y], color=col, marker=">", s=18, zorder=5)
        mk = "D" if is_pool else "o"
        ax_b.scatter([est], [y], color=col, s=36 if is_pool else 26, marker=mk, zorder=4, edgecolors="white", linewidths=0.5)
        txt = f"{est:+.2f} [{ard['lo90_pp']:+.2f}, {ard['hi90_pp']:+.2f}]".replace("-", "\u2212")
        ax_b.text(10.6, y, txt, va="center", ha="left", fontsize=6.4, fontweight="bold" if is_pool else "normal", color=col, clip_on=False)

    ax_b.set_xlim(-10.0, 10.0)
    ax_b.set_xticks([-8, -5, -3, 0, 3, 5, 8])
    ax_b.set_xticklabels(["\u22128", "\u22125", "\u22123", "0", "+3", "+5", "+8"], fontsize=6.4)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([])
    ax_b.set_xlabel("Absolute Risk Difference, pp (90% thick, 95% thin CI)", fontsize=7.0)
    ax_b.set_title("Absolute Risk Difference (±3.0 pp Margin)", fontsize=8.0, fontweight="bold", pad=8)

    save_fig(fig, "Figure_1", is_main=True)


# ==============================================================================
# FIGURE 2: Blinded RCT Parity vs FAERS Heterogeneity & Non-HCP/HCP RCDI
# ==============================================================================
def make_figure_2():
    H_IN = 132.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.165, right=0.975, top=0.79, bottom=0.145, wspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.012, 0.975, "A")
    panel_tag(fig, 0.525, 0.975, "B")

    tbf = RES["tost_by_family"]
    tp = RES["tost_pooled_5fam"]
    rct_sae = RES["ctgov_rcts"]["pooled_sae_rr_reml_knha"]
    rct_dth = RES["ctgov_rcts"]["pooled_death_rr_14_reml_knha"]
    nd_p = RES["nocebo_deconvolution"]["pooled_5fam"]
    nd_f = RES["nocebo_deconvolution"]["by_family"]

    y_labels_a = [
        "Blinded RCTs\nPooled SAE (k=21)",
        "Blinded RCTs\nMortality (k=14)",
    ] + [FAM_LBL[f] for f in FAMS] + ["FAERS Pooled\n(I² = 71%–98%)"]
    # Explicit y-coordinates with extra vertical breathing room between RCT block and FAERS block
    ys_a = np.array([7.55, 6.55, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0])

    # Restrict RCT [0.80, 1.25] equivalence shading strictly to the top two Blinded RCT rows!
    y_rct_bot = ys_a[1] - 0.44
    y_rct_top = ys_a[0] + 0.48
    ax_a.fill_betweenx([y_rct_bot, y_rct_top], 0.80, 1.25, color=C_EQ_BG, alpha=0.92, zorder=0)
    ax_a.plot([0.80, 0.80], [y_rct_bot, y_rct_top], color=C_GREEN, lw=0.65, ls=":", zorder=1)
    ax_a.plot([1.25, 1.25], [y_rct_bot, y_rct_top], color=C_GREEN, lw=0.65, ls=":", zorder=1)
    ax_a.axvline(1.0, color="#222222", lw=0.8, ls="--", zorder=1)
    # Clear visual divider separating Blinded RCT RRs (top) from Spontaneous FAERS aRORs (lower)
    div_y = 5.95
    ax_a.axhline(div_y, color="#333333", lw=1.0, ls="-", zorder=2)
    ax_a.axhline(0.5, color="#888888", lw=0.6, ls="-", zorder=1)
    ax_a.text(5.05, ys_a[0] + 0.44, "Blinded RCT RR", fontsize=6.0, style="italic", color="#222222", ha="right", va="top")
    ax_a.text(5.05, div_y - 0.14, "Spontaneous FAERS aROR", fontsize=6.0, style="italic", color="#444444", ha="right", va="top")

    # Plot both RCT rows with 90% thick (TOST) + 95% thin CI
    for y_r, st_r, col_r, txt_r in [
        (ys_a[0], rct_sae, "#000000", f"RR {rct_sae['est']:.2f} [{rct_sae['lo90']:.2f}–{rct_sae['hi90']:.2f}]"),
        (ys_a[1], rct_dth, C_RED, f"RR {rct_dth['est']:.2f} [{rct_dth['lo90']:.2f}–{rct_dth['hi90']:.2f}]"),
    ]:
        ax_a.plot([st_r["lo95"], st_r["hi95"]], [y_r, y_r], color=col_r, lw=1.0, alpha=0.65, zorder=2)
        ax_a.plot([st_r["lo90"], st_r["hi90"]], [y_r, y_r], color=col_r, lw=2.5, zorder=3)
        ax_a.scatter([st_r["est"]], [y_r], color=col_r, marker="D", s=30, zorder=4, edgecolors="white", linewidths=0.4)
        ax_a.text(st_r["hi95"] * 1.07, y_r, txt_r, fontsize=6.0, va="center", fontweight="bold", color=col_r)

    offsets = [("Hard_Composite", +0.18, C_NAVY, "o", "FAERS Hard Composite"),
               ("Death", 0.0, C_RED, "s", "FAERS All-Cause Death"),
               ("Organ_Hard", -0.18, C_GREEN, "^", "FAERS Organ-Specific")]
    handles_a = []
    for idx_f, fk in enumerate(FAMS):
        yc = ys_a[idx_f + 2]
        for ep, dy, col, mk, leg in offsets:
            st = tbf[fk][ep]["primary"]
            ax_a.plot([st["lo95"], st["hi95"]], [yc + dy, yc + dy], color=col, lw=1.2, zorder=2)
            sc = ax_a.scatter([st["aor"]], [yc + dy], color=col, marker=mk, s=21, zorder=3,
                              label=leg if idx_f == 0 else None)
            if idx_f == 0:
                handles_a.append(sc)
    handles_a.append(Patch(facecolor=C_EQ_BG, edgecolor=C_GREEN, lw=0.5, ls=":", label="RCT [0.80, 1.25] TOST band"))

    for ep, dy, col, mk in [("Hard_Composite", +0.15, C_NAVY, "o"), ("Death", 0.0, C_RED, "s"), ("Organ_Hard", -0.15, C_GREEN, "^")]:
        st = tp[ep]
        ax_a.plot([st["lo95"], st["hi95"]], [ys_a[-1] + dy, ys_a[-1] + dy], color=col, lw=1.6, zorder=2)
        ax_a.scatter([st["est"]], [ys_a[-1] + dy], color=col, marker=mk, s=25, zorder=3)

    clean_log_x(ax_a, [0.5, 0.8, 1.0, 1.25, 2.0, 4.0], ["0.5", "0.8", "1.0", "1.25", "2.0", "4.0"])
    ax_a.set_xlim(0.45, 5.2)
    ax_a.set_ylim(-0.55, ys_a[0] + 0.55)
    ax_a.set_yticks(ys_a)
    ax_a.set_yticklabels(y_labels_a, fontsize=6.2)
    ax_a.set_xlabel("RCT RR (90%/95% CI) vs. FAERS aROR (95% CI)", fontsize=6.9)
    ax_a.set_title("Blinded RCT Parity vs. FAERS Dispersion", fontsize=7.8, fontweight="bold", pad=29)
    ax_a.legend(handles=handles_a, loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, fontsize=6.0, frameon=False, columnspacing=0.65, handletextpad=0.35)

    items_b = [
        ("Pooled Death\n(RCDI 1.39***)", nd_p["Death"]),
        ("Pooled Hard Comp.\n(RCDI 1.24***)", nd_p["Hard_Composite"]),
        ("Pooled Organ Tox.\n(RCDI 0.81)", nd_p["Organ_Hard"]),
        ("Trastuzumab Death\n(RCDI 1.87*)", nd_f["trastuzumab"]["Death"]),
        ("Bevacizumab Death\n(RCDI 1.39*)", nd_f["bevacizumab"]["Death"]),
        ("Rituximab Death\n(RCDI 1.56*)", nd_f["rituximab"]["Death"]),
        ("Pegfilgrastim Death\n(RCDI 1.81***)", nd_f["pegfilgrastim"]["Death"]),
        ("Filgrastim Death\n(RCDI 1.99***)", nd_f["filgrastim"]["Death"]),
    ]
    ys_b = np.arange(len(items_b))[::-1]
    ax_b.axvline(1.0, color="#222222", lw=0.8, ls="--", zorder=1)
    ax_b.axhline(len(items_b) - 3.5, color="#888888", lw=0.6, ls="-")
    for idx_i, (lbl, st) in enumerate(items_b):
        yc = ys_b[idx_i]
        ax_b.plot([st["lo_hp"], st["hi_hp"]], [yc + 0.14, yc + 0.14], color=C_NAVY, lw=1.4, zorder=2)
        ax_b.scatter([st["aor_hp"]], [yc + 0.14], color=C_NAVY, marker="o", s=24, zorder=3,
                     label="HCP" if idx_i == 0 else None)
        ax_b.plot([st["lo_cons"], st["hi_cons"]], [yc - 0.14, yc - 0.14], color=C_VERM, lw=1.4, zorder=2)
        ax_b.scatter([st["aor_consumer"]], [yc - 0.14], color=C_VERM, marker="D", s=24, zorder=3,
                     label="Non-HCP (Consumer/Other)" if idx_i == 0 else None)

    clean_log_x(ax_b, [0.5, 0.8, 1.0, 1.5, 2.5, 5.0, 8.0], ["0.5", "0.8", "1.0", "1.5", "2.5", "5.0", "8.0"])
    ax_b.set_xlim(0.45, 9.2)
    ax_b.set_yticks(ys_b)
    ax_b.set_yticklabels([x[0] for x in items_b], fontsize=6.3)
    ax_b.set_xlabel("Reporter-Stratified FAERS aROR (95% CI)", fontsize=7.0)
    ax_b.set_title("Non-HCP vs. HCP Reporting Divergence (RCDI)", fontsize=7.8, fontweight="bold", pad=29)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, fontsize=6.0, frameon=False, columnspacing=0.6, handletextpad=0.35)

    save_fig(fig, "Figure_2", is_main=True)


# ==============================================================================
# FIGURE 3: Descriptive Health Canada Vigilance Quarterly Trend (2015Q1-2026Q2)
# ==============================================================================
def make_figure_3():
    H_IN = 106.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.975, top=0.88, bottom=0.17, wspace=0.45)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.545, 0.975, "B")

    qrows = RES["canada_vigilance"]["descriptive_quarterly_series"]
    ts = np.array([r["t"] for r in qrows])
    yqs = [r["yq"] for r in qrows]
    bio_sh = np.array([r["bio_share_pct"] for r in qrows])
    n_all = np.array([r["n_all"] for r in qrows])
    hard_r = np.array([r["hard_rate_pct"] for r in qrows])
    dth_r = np.array([r["death_rate_pct"] for r in qrows])
    noc_r = np.array([r["nocebo_rate_pct"] for r in qrows])

    idx_19q1 = yqs.index("2019-Q1") + 1
    idx_23q4 = yqs.index("2023-Q4") + 1

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    # Draw rollout shading on ax_a2 BEHIND the bars so bars remain crisp & vivid inside 2019-2023!
    ax_a2.axvspan(idx_19q1, idx_23q4, color="#E2E8F0", alpha=0.45, zorder=0)
    ax_a2.bar(ts, n_all, width=0.68, color="#94A3B8", edgecolor="#475569", linewidth=0.35, alpha=0.78, zorder=2)
    ax_a2.set_ylabel("Quarterly Non-Oncology-Excluded Reports (n)", fontsize=6.6, color="#334155")
    ax_a2.tick_params(axis="y", labelsize=6.5, colors="#334155")
    ax_a2.set_ylim(0, max(n_all) * 1.35)

    ax_a.plot(ts, bio_sh, color=C_NAVY, lw=2.0, marker="o", ms=2.6, zorder=4)
    ax_a.set_zorder(ax_a2.get_zorder() + 1)
    ax_a.patch.set_visible(False)
    ax_a.set_ylim(0, 108)
    ax_a.set_ylabel("Biosimilar Share of Branded Reports (%)", fontsize=7.2, color=C_NAVY)
    ax_a.text((idx_19q1 + idx_23q4) / 2, 102, "Staggered provincial\n& NOC rollout", ha="center", va="top", fontsize=6.1, color=C_SLATE)
    ax_a.annotate(f"2026-Q2:\n{bio_sh[-1]:.1f}%", xy=(ts[-1], bio_sh[-1]), xytext=(ts[-1] - 11, 78),
                  fontsize=6.4, fontweight="bold", color=C_NAVY,
                  arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))

    tick_idx = [i + 1 for i, q in enumerate(yqs) if q.endswith("-Q1") and int(q[:4]) % 2 == 1]
    tick_lbl = [yqs[i - 1][:4] for i in tick_idx]
    ax_a.set_xticks(tick_idx)
    ax_a.set_xticklabels(tick_lbl, fontsize=6.8)
    ax_a.set_xlabel("Calendar Year (2015-Q1 to 2026-Q2)", fontsize=7.3)
    ax_a.set_title("Biosimilar Share of Branded Reports & Volume", fontsize=7.8, fontweight="bold", pad=7)

    ax_b.axvspan(idx_19q1, idx_23q4, color="#EEF2F7", alpha=0.8, zorder=0)
    ax_b.plot(ts, hard_r, color=C_NAVY, lw=1.7, marker="o", ms=2.3, label="Hard Clinical Composite (%)")
    ax_b.plot(ts, dth_r, color=C_RED, lw=1.7, marker="s", ms=2.3, label="All-Cause Death Mention (%)")
    ax_b.plot(ts, noc_r, color=C_ORANGE, lw=1.7, marker="^", ms=2.5, label="Perceived Ineffectiveness (%)")
    ax_b.set_ylim(0, max(hard_r) * 1.25)
    ax_b.set_xticks(tick_idx)
    ax_b.set_xticklabels(tick_lbl, fontsize=6.8)
    ax_b.set_xlabel("Calendar Year (2015-Q1 to 2026-Q2)", fontsize=7.3)
    ax_b.set_ylabel("Proportion of Quarterly Non-Oncology-Excluded Reports (%)", fontsize=6.4)
    ax_b.set_title("Descriptive Quarterly Event Composition", fontsize=8.0, fontweight="bold", pad=8)
    ax_b.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="white", edgecolor="#CCCCCC")

    save_fig(fig, "Figure_3", is_main=True)


# ==============================================================================
# SUPPLEMENTARY FIGURE S1 (Order #1): Exploratory Staggered Canada Family ITS & Weber Post-Launch Trend
# ==============================================================================
def make_figure_s1():
    H_IN = 112.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.135, right=0.975, top=0.80, bottom=0.16, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.012, 0.975, "A")
    panel_tag(fig, 0.515, 0.975, "B")

    sits = RES["canada_vigilance"]["supp_staggered_family_its"]
    fkeys = list(sits.keys())
    y_pos = np.arange(len(fkeys))[::-1]
    ax_a.axvline(0.0, color="#222222", lw=0.8, ls="--")
    for idx, fk in enumerate(fkeys):
        y = y_pos[idx]
        for ep, dy, col, mk, leg in [("hard_rate_pct", +0.16, C_NAVY, "o", "Hard Composite"),
                                      ("death_rate_pct", 0.0, C_RED, "s", "All-Cause Death"),
                                      ("nocebo_rate_pct", -0.16, C_ORANGE, "^", "Perceived Ineff.")]:
            st = sits[fk][ep]
            lo = st["level_change"] - 1.96 * st["level_se"]
            hi = st["level_change"] + 1.96 * st["level_se"]
            ax_a.plot([lo, hi], [y + dy, y + dy], color=col, lw=1.35)
            ax_a.scatter([st["level_change"]], [y + dy], color=col, marker=mk, s=24,
                         label=leg if idx == 0 else None)
    ax_a.set_xlim(-18, 43)
    ax_a.set_xticks([-15, 0, 15, 30, 40])
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([f"{FAM_LBL[f]}\n({sits[f]['entry_yq']})" for f in fkeys], fontsize=6.6)
    ax_a.set_xlabel("WLS-Seasonality-HAC Level Shift, pp (95% CI)", fontsize=7.0)
    ax_a.set_title("Canada Staggered Family ITS (Exploratory)", fontsize=7.9, fontweight="bold", pad=26)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, fontsize=6.0, frameon=False, columnspacing=0.7, handletextpad=0.35)

    wb = RES["weber_trajectory"]["bins"]
    xb = np.arange(len(wb))
    ax_b.plot(xb, [b["symp_pct"] for b in wb], color=C_VERM, lw=1.8, marker="o", ms=3.5, label="Subjective Symptoms (%)")
    ax_b.plot(xb, [b["death_pct"] for b in wb], color=C_NAVY, lw=1.8, marker="s", ms=3.5, label="All-Cause Death (%)")
    ax_b.plot(xb, [b["anaph_pct"] for b in wb], color=C_GREEN, lw=1.8, marker="^", ms=3.8, label="Anaphylaxis / IRR (%)")
    ax_b.plot(xb, [b["nocebo_pct"] for b in wb], color=C_ORANGE, lw=1.8, marker="D", ms=3.3, label="Ineffectiveness (%)")
    ax_b.set_ylim(1.2, 27.5)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["Yr 1\n(Launch)", "Yr 2", "Yr 3", "Yr 4", "Yr 5", "Yr 6+"], fontsize=6.3)
    ax_b.set_ylabel("Biosimilar Report Composition (%)", fontsize=7.1)
    ax_b.set_xlabel("Years Since First Regulatory Approval", fontsize=7.1)
    ax_b.set_title("Post-Launch Event-Composition Trajectory (FAERS)", fontsize=7.7, fontweight="bold", pad=26)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=2, fontsize=6.0, frameon=False, columnspacing=0.6, handletextpad=0.35)

    save_fig(fig, "Figure_S1", is_main=False)


# ==============================================================================
# SUPPLEMENTARY FIGURE S2 (Order #2): US vs Non-US Brand/Suffix Traceability & Concurrent Tipping-Point
# ==============================================================================
def make_figure_s2():
    H_IN = 118.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.09, right=0.905, top=0.74, bottom=0.15, wspace=0.31)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.51, 0.975, "B")

    tr = RES["traceability_and_tipping_point"]
    yrs = [str(y) for y in range(2015, 2027)]
    xs = np.arange(len(yrs))
    ov = [tr["yearly_overall_pct"][y] for y in yrs]
    us_v = [tr["yearly_us_pct"][y] for y in yrs]
    nu_v = [tr["yearly_nonus_pct"][y] for y in yrs]
    ax_a.plot(xs, us_v, color=C_NAVY, lw=2.1, marker="s", ms=3.1, zorder=5, label="US-Only (All 5)")
    ax_a.plot(xs, ov, color="#000000", lw=2.1, marker="o", ms=3.1, zorder=5, label="Overall (All 5)")
    ax_a.plot(xs, nu_v, color=C_SLATE, lw=1.7, ls="-.", marker="^", ms=3.0, zorder=4, label="Non-US (All 5)")
    for fk in FAMS:
        vals = [tr["by_family"][fk]["yearly_traceability_pct"][y] for y in yrs]
        ax_a.plot(xs, vals, color=FAM_COL[fk], lw=1.0, ls=":", marker=".", ms=2.4, alpha=0.85, zorder=2, label=FAM_LBL[fk])
    ax_a.set_xticks(xs[::2])
    ax_a.set_xticklabels(yrs[::2], fontsize=6.7)
    ax_a.set_ylim(0, 104)
    ax_a.set_ylabel("Brand / 4-Letter Suffix Traceability (%)", fontsize=7.0)
    ax_a.set_xlabel("Reporting Year (2015–2026-Q3)", fontsize=7.1)
    ax_a.set_title("2015–2026 FAERS Traceability (N = 464,992; US vs. Non-US)", fontsize=7.2, fontweight="bold", pad=38)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), fontsize=6.0, ncol=3, frameon=False, columnspacing=0.45, handletextpad=0.3)

    grid = tr["by_family"]["trastuzumab"]["tipping_point_grid"]
    f_vals = sorted(set(g["f_bio"] for g in grid))
    m_vals = sorted(set(g["risk_mult"] for g in grid))
    mat = np.zeros((len(f_vals), len(m_vals)))
    for g in grid:
        mat[f_vals.index(g["f_bio"]), m_vals.index(g["risk_mult"])] = g["combined_or"]
    im = ax_b.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0.95, vmax=2.45)
    for i in range(len(f_vals)):
        for j in range(len(m_vals)):
            v = mat[i, j]
            ax_b.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.7,
                      fontweight="bold" if v > 1.25 else "normal",
                      color="white" if v >= 1.85 else "#111111")
    ax_b.set_xticks(range(len(m_vals)))
    ax_b.set_xticklabels([f"{m:.2f}\u00d7" for m in m_vals], fontsize=6.5)
    ax_b.set_yticks(range(len(f_vals)))
    ax_b.set_yticklabels([f"{int(f*100)}%" for f in f_vals], fontsize=6.7)
    ax_b.set_xlabel("Assumed Biosimilar Mortality Multiplier in Bare-INN Pool", fontsize=6.6)
    ax_b.set_ylabel("Biosimilar Share of Unattributed INN", fontsize=6.9)
    ax_b.set_title("Trastuzumab Concurrent-Era Tipping-Point OR (u = 10.8%)", fontsize=7.2, fontweight="bold", pad=38)
    cb = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04, ticks=[1.0, 1.25, 1.5, 2.0, 2.4])
    cb.ax.tick_params(labelsize=6.2)
    cb.set_label("Combined Mortality OR", fontsize=6.5)

    save_fig(fig, "Figure_S2", is_main=False)


# ==============================================================================
# SUPPLEMENTARY FIGURE S3 (Order #3): 26-PT Empirical Null Calibration & 24-Spec Multiverse
# ==============================================================================
def make_figure_s3():
    H_IN = 114.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.10, right=0.97, top=0.77, bottom=0.155, wspace=0.31)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.012, 0.975, "A")
    panel_tag(fig, 0.515, 0.975, "B")

    en = RES["empirical_null_30pt"]
    lors = np.array(en["log_ors"])
    ses = np.array(en["ses"])
    mu, sig = en["mu_exact"], en["sigma_exact"]
    ax_a.axvline(0.0, color="#666666", lw=0.8, ls="--")
    mu_lbl = f"{mu:.3f}".replace("-", "\u2212")
    ax_a.axvline(mu, color=C_RED, lw=1.4, ls="-", label=f"Empirical null (μ = {mu_lbl}, σ = {sig:.3f})")
    ax_a.scatter(lors, ses, color=C_NAVY, s=22, alpha=0.85, zorder=3)
    se_grid = np.linspace(0.02, max(ses) * 1.12, 100)
    ax_a.plot(1.96 * se_grid, se_grid, color="#888888", lw=0.85, ls=":", label="Uncalibrated P=0.05")
    ax_a.plot(-1.96 * se_grid, se_grid, color="#888888", lw=0.85, ls=":")
    cal_w = 1.96 * np.sqrt(se_grid ** 2 + sig ** 2)
    ax_a.plot(mu + cal_w, se_grid, color=C_RED, lw=1.0, ls="--", label=f"Calibrated P=0.05 (FP {en['fp_uncal_pct']:.1f}%→{en['fp_cal_pct']:.1f}%)")
    ax_a.plot(mu - cal_w, se_grid, color=C_RED, lw=1.0, ls="--")
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Negative-Control Log Reporting OR", fontsize=7.1)
    ax_a.set_ylabel("Standard Error", fontsize=7.1)
    ax_a.set_title(f"Negative-Control Empirical Null (n = {en['n_pts']} PTs)", fontsize=7.9, fontweight="bold", pad=34)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=1, fontsize=6.0, frameon=False, labelspacing=0.25)

    specs = RES["multiverse_24"]["specs"]
    eps = [("Hard_Composite", "Hard\nComposite", C_NAVY),
           ("Death", "All-Cause\nDeath", C_RED),
           ("Anaph_IRR", "Anaph. /\nIRR", C_GREEN),
           ("Nocebo_Ineff", "Perceived\nIneff.", C_ORANGE)]
    # NO green equivalence band on FAERS multiverse (per READUS-PV / ISoP non-equivalence principle!)
    ax_b.axhline(1.0, color="#222222", lw=0.85, ls="--", zorder=1)
    for idx, (ek, elbl, col) in enumerate(eps):
        vals = sorted([s["eps"][ek]["aror"] for s in specs if ek in s["eps"]])
        xs_j = idx + np.linspace(-0.22, 0.22, len(vals))
        ax_b.scatter(xs_j, vals, color=col, s=16, alpha=0.82, zorder=3)
        med = float(np.median(vals))
        ax_b.plot([idx - 0.28, idx + 0.28], [med, med], color="#000000", lw=2.0, zorder=4)
    ax_b.set_yscale("log")
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_yticks([0.4, 0.7, 1.0, 1.5, 2.0, 3.0])
    ax_b.set_yticklabels(["0.4", "0.7", "1.0", "1.5", "2.0", "3.0"], fontsize=6.7)
    ax_b.set_ylim(0.38, 3.4)
    ax_b.set_xticks(range(len(eps)))
    ax_b.set_xticklabels([e[1] for e in eps], fontsize=6.6)
    ax_b.set_ylabel("Covariate-Adjusted Reporting OR (24 Specs)", fontsize=6.9)
    ax_b.set_title("24-Specification Adjusted FAERS Multiverse", fontsize=7.8, fontweight="bold", pad=34)
    h_b = [
        plt.Line2D([0], [0], color="#222222", lw=0.85, ls="--", label="Unity reference (aROR = 1.0)"),
        plt.Line2D([0], [0], color="#000000", lw=2.0, label="24-spec median aROR"),
    ]
    ax_b.legend(handles=h_b, loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=1, fontsize=6.0, frameon=False, labelspacing=0.3)

    save_fig(fig, "Figure_S3", is_main=False)


def audit_vector_pdfs():
    print("\n=== VECTOR PDF AUDIT ===")
    for stale in ("Figure_4.pdf", "Figure_5.pdf"):
        sp = SUB_FIG_DIR / stale
        if sp.exists():
            sp.unlink()
    for stem in ("Figure_1", "Figure_2", "Figure_3", "Figure_S1", "Figure_S2", "Figure_S3"):
        p = FIG_DIR / f"{stem}.pdf"
        raw = p.read_bytes()
        sz_mb = len(raw) / (1024 * 1024)
        type3 = len(re.findall(rb"/Subtype\s*/Type3\b", raw))
        sizes = []
        for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
            blk = m.group(1)
            try:
                blk = zlib.decompress(blk)
            except Exception:
                pass
            for fm in re.finditer(rb"/[A-Za-z0-9_]+\s+([0-9.]+)\s+Tf", blk):
                val = float(fm.group(1))
                if val > 0:
                    sizes.append(val)
        min_pt = min(sizes) if sizes else 6.0
        assert type3 == 0, f"{stem} has Type 3 fonts!"
        assert sz_mb < 2.5, f"{stem} exceeds 2.5 MB!"
        assert min_pt >= 6.0, f"{stem} min font {min_pt:.2f}pt < 6.0 pt!"
        print(f"  [PASS] {stem}.pdf | {sz_mb:.3f} MB | Type3={type3} | min_font={min_pt:.2f} pt")


def main():
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_s1()
    make_figure_s2()
    make_figure_s3()
    audit_vector_pdfs()


if __name__ == "__main__":
    main()
