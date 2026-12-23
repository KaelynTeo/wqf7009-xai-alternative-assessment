"""Mock-up of the credit analyst's explanation dashboard (report Figure 1.2), drawn from real outputs for client C."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common import FIG, OUT

S = json.load(open(os.path.join(OUT, "shap_results.json")))
M = json.load(open(os.path.join(OUT, "metrics.json")))
X = json.load(open(os.path.join(OUT, "extra_results.json")))
C = S["cases"]["C_borderline"]
thr = M["test"]["mlp"]["threshold"]
cf = pd.read_csv(os.path.join(OUT, "dice_genetic_case_row531.csv"), index_col=0)
orig = cf.loc["Original"]

plt.rcParams["text.parse_math"] = False
NAVY, GREY, RED, BLUE, LIGHT, GREEN, AMBER = "#1F3864", "#6B7280", "#D9534F", "#2F6DB5", "#F3F5F9", "#2E7D32", "#B26A00"
fig = plt.figure(figsize=(13, 7.6), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 130); ax.set_ylim(0, 76); ax.axis("off")


def card(x, y, w, h, title=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec="#D0D5DD", lw=1))
    if title:
        ax.text(x + 1.5, y + h - 2.2, title, fontsize=10.5, weight="bold", color=NAVY, va="center")


ax.add_patch(FancyBboxPatch((0, 0), 130, 76, boxstyle="square,pad=0", fc=LIGHT, ec="none"))
# header
ax.add_patch(FancyBboxPatch((0, 69.5), 130, 6.5, boxstyle="square,pad=0", fc=NAVY, ec="none"))
ax.text(2, 72.8, "Credit Review Workbench  ·  Explanation view", color="white", fontsize=13, weight="bold", va="center")
ax.text(128, 72.8, "Analyst: credit risk team   |   Model: MLP v1.0 (validated)   |   MOCK-UP", color="#C9D3E6", fontsize=8.5, ha="right", va="center")

# score card
card(1.5, 30, 38, 37.5, "Client C · card account (test record)")
p = C["prob"]
ax.text(3, 59.5, f"{p:.1%}", fontsize=26, weight="bold", color=RED, va="center")
ax.text(3, 55.2, "predicted probability of default next month", fontsize=8, color=GREY)
ax.add_patch(FancyBboxPatch((3, 51.8), 34, 1.6, boxstyle="round,pad=0,rounding_size=0.8", fc="#E5E7EB", ec="none"))
ax.add_patch(FancyBboxPatch((3, 51.8), 34 * p, 1.6, boxstyle="round,pad=0,rounding_size=0.8", fc=RED, ec="none"))
ax.plot([3 + 34 * thr] * 2, [51.2, 54.0], color="black", lw=1.2)
ax.text(3 + 34 * thr, 50.6, f"review level {thr:.3f}", fontsize=7, ha="center", color="black")
ax.add_patch(FancyBboxPatch((25.5, 58), 12, 4, boxstyle="round,pad=0.2,rounding_size=0.8", fc="#FDECEA", ec=RED))
ax.text(31.5, 60, "FLAG: REVIEW", fontsize=9, weight="bold", color=RED, ha="center", va="center")
ax.text(3, 47.0, "Borderline case: score within 0.1 pt of the review level", fontsize=7.5, color=AMBER, weight="bold")
snap = [("Credit limit", f"NT${orig['LIMIT_BAL']:,.0f}"), ("Status Sep / Aug", "1 / 2 months late"),
        ("Bill Sep", f"NT${orig['BILL_AMT1']:,.0f}"), ("Paid Sep / Aug", f"NT${orig['PAY_AMT1']:,.0f} / NT${orig['PAY_AMT2']:,.0f}"),
        ("Actual outcome (test label)", "no default")]
ax.text(3, 43.6, "Account snapshot", fontsize=8.5, weight="bold", color=NAVY)
for i, (a, b) in enumerate(snap):
    ax.text(3, 40.6 - i * 2.4, a, fontsize=7.8, color=GREY, va="center")
    ax.text(37.5, 40.6 - i * 2.4, b, fontsize=7.8, ha="right", va="center")

# reasons (local SHAP)
card(41, 30, 47, 37.5, "Why was this client flagged?  (local DeepSHAP reason codes)")
labels = {"PAY_AMT1": "Amount paid Sep = NT$10", "PAY_0": "Sep status: 1 month late", "LIMIT_BAL": "Credit limit NT$200,000",
          "PAY_2": "Aug status: 2 months late", "BILL_AMT2": "Aug bill NT$4,803", "AGE": "Age 54 (sensitive)",
          "PAY_AMT3": "Amount paid Jul NT$12,000", "SEX": "Sex = male (sensitive)"}
top = C["top"][:7]
y0 = 61.5
mx = max(abs(t[2]) for t in top)
for i, (f, v, s) in enumerate(top):
    y = y0 - i * 4.0
    sens = f in ("AGE", "SEX", "MARRIAGE", "EDUCATION")
    ax.text(42.5, y, labels.get(f, f), fontsize=8.3, va="center", color=AMBER if sens else "black")
    x0, w = 68, 15 * abs(s) / mx
    ax.add_patch(FancyBboxPatch((x0 if s > 0 else x0 - w, y - 1.1), w, 2.2, boxstyle="square,pad=0", fc=RED if s > 0 else BLUE, ec="none"))
    ax.text(x0 + (w + 0.6 if s > 0 else -w - 0.6), y, f"{s:+.2f}", fontsize=7.5, va="center", ha="left" if s > 0 else "right")
ax.plot([68, 68], [33.5, 63.5], color=GREY, lw=0.8)
ax.text(42.5, 32.2, "Red raises risk, blue lowers it (log-odds). Amber = sensitive attribute: shown for audit,\n"
        "never used as a reason in customer notices without compliance review.", fontsize=6.8, color=GREY, va="center")

# recourse (DiCE)
card(1.5, 4, 86.5, 24, "What would change the outcome?  (DiCE counterfactuals; past history, age, sex, education, marriage fixed)")
cols = ["Option", "Sep status", "Amount paid Sep", "Sep bill", "New risk", "Main action"]
xs = [3, 13.5, 29, 50, 66, 74]
for x, c in zip(xs, cols):
    ax.text(x, 22.3, c, fontsize=8, weight="bold", color=NAVY)
stat = {1.0: "1 month late", 0.0: "code 0 (undocumented)", -1.0: "paid duly", -2.0: "code -2 (undocumented)"}
for i, idx in enumerate([c for c in cf.index if c.startswith("CF")][:3]):
    r = cf.loc[idx]; y = 18.6 - i * 4.4
    ax.add_patch(FancyBboxPatch((2.5, y - 1.7), 84, 3.4, boxstyle="round,pad=0,rounding_size=0.6", fc="#F8FAFC" if i % 2 == 0 else "white", ec="none"))
    vals = [f"Option {i + 1}",
            stat.get(r["PAY_0"], r["PAY_0"]) + (" *" if r["PAY_0"] != orig["PAY_0"] else ""),
            f"NT${orig['PAY_AMT1']:,.0f} → NT${r['PAY_AMT1']:,.0f} *" if r["PAY_AMT1"] != orig["PAY_AMT1"] else "unchanged",
            f"NT${orig['BILL_AMT1']:,.0f} → NT${r['BILL_AMT1']:,.0f} *" if r["BILL_AMT1"] != orig["BILL_AMT1"] else "unchanged",
            f"{r['p(default)']:.0%}", ("pay more / lower balance" if r["PAY_0"] == orig["PAY_0"] else ("pay Sep on time" if r["PAY_0"] == -1 else "status code change*"))]
    for x, v in zip(xs, vals):
        ax.text(x, y, v, fontsize=8, va="center", color=GREEN if x == 68 else "black")
qg = pd.read_csv(os.path.join(OUT, "dice_genetic_query_metrics.csv")).set_index("row")
qr = pd.read_csv(os.path.join(OUT, "dice_random_query_metrics.csv")).set_index("row")
ncf = [c for c in cf.index if c.startswith("CF")]
yb = 18.6 - len(ncf) * 4.4
ax.text(3, yb, "Search coverage for this client", fontsize=8, weight="bold", color=NAVY, va="center")
ax.text(3, yb - 3.0, f"Genetic search: {int(qg.loc[C['row'], 'n_cf'])} distinct option(s)   ·   Random search: {int(qr.loc[C['row'], 'n_cf'])} within 90 s   ·   "
        f"Best-case setting (all three fields at their most favourable values): risk {qg.loc[C['row'], 'p_best_case']:.0%}", fontsize=7.8, va="center")
ax.text(3, yb - 6.0, "Before offering an option, the analyst confirms the client can still act on it in this billing cycle.", fontsize=7.8, va="center", color=AMBER)
ax.text(3, 5.6, "* changed value. Current-cycle fields only (Sep payment, Sep balance, Sep status). Options describe the model, not a promise; analyst validates first.", fontsize=6.8, color=GREY)

# governance panel
card(90, 30, 38.5, 37.5, "Trust & governance checks")
F = X["faithfulness"]
items = [("Explanation complete", f"additivity error {S['additivity_max_abs_error']:.1e}", GREEN),
         ("Explanation faithful", f"comprehensiveness {F['comprehensiveness_aopc_shap']:.2f} vs random {F['comprehensiveness_aopc_random']:.2f}", GREEN),
         ("SHAP–DiCE agree", f"top driver changed in {X['agreement']['genetic']['top_actionable_shap_feature_changed']:.0%} of options", GREEN),
         ("Group monitor (FPR)", f"men {M['fairness']['SEX']['male']['fpr']:.1%} vs women {M['fairness']['SEX']['female']['fpr']:.1%}", AMBER),
         ("Known model issue", "Aug-delay effect non-monotonic", AMBER),
         ("Data note", "Status codes 0 / -2 undocumented by UCI", AMBER)]
for i, (a, b, c) in enumerate(items):
    y = 61.8 - i * 5.0
    ax.add_patch(plt.Circle((92.2, y), 0.8, color=c))
    ax.text(94, y + 0.9, a, fontsize=8.3, weight="bold", va="center")
    ax.text(94, y - 1.2, b, fontsize=7.3, color=GREY, va="center")

# actions
card(90, 4, 38.5, 24, "Analyst decision (human oversight)")
for i, (t, c) in enumerate([("Approve (no action)", GREEN), ("Override flag with reason", BLUE), ("Escalate to senior credit", AMBER),
                            ("Send options letter (validated)", NAVY)]):
    y = 21.2 - i * 3.9
    ax.add_patch(FancyBboxPatch((92, y - 1.35), 34.5, 2.7, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=c, lw=1.3))
    ax.text(109.25, y, t, fontsize=8.5, color=c, ha="center", va="center", weight="bold")
ax.text(92, 5.3, "Every decision and override is logged with the explanation shown.", fontsize=6.8, color=GREY)
plt.savefig(os.path.join(FIG, "analyst_dashboard_mockup.png"), dpi=200)
print("saved")
