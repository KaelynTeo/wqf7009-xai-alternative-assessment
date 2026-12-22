"""Task 1 figure: proposed XAI-driven credit-risk workflow (method -> stakeholder)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import FIG

fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")


def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, weight="bold", color="#1E2A3A")
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=8.6, color="#333333", linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#555555"))


box(0.2, 2.35, 2.1, 1.6, "Client data", "limit, demographics,\n6-month repayment\nstatus, bills, payments", "#EEF2F7", "#5B6C84")
box(2.8, 2.35, 2.1, 1.6, "Black-box DNN", "MLP 128-64-32\np(default next month)\n+ decision threshold", "#E9E3F5", "#5B3FA0")
arrow(2.3, 3.15, 2.8, 3.15)

methods = [
    (5.5, 4.75, "Global DeepSHAP", "ranking, beeswarm,\ndependence plots", "#FDECEC", "#C8374B"),
    (5.5, 3.35, "Local DeepSHAP", "reason codes per\napplication (top drivers)", "#FDECEC", "#C8374B"),
    (5.5, 1.95, "DiCE counterfactuals", "actionable recourse:\n'what would change it'", "#E7F2EC", "#2E7D4F"),
    (5.5, 0.55, "Fairness + TCAV audit", "group error rates, SHAP of\nprotected attributes, concepts", "#FBF0E4", "#C2702E"),
]
for x, y, t, b, fc, ec in methods:
    box(x, y, 2.5, 1.2, t, b, fc, ec)
    arrow(4.9, 3.15, 5.5, y + 0.6)

stake = [
    (9.0, 4.75, "Model validators, regulators", "Is the model sound, stable,\ncompliant? (model risk, AI Act)"),
    (9.0, 3.35, "Credit analysts / underwriters", "Why was this client flagged?\nOverride or approve"),
    (9.0, 1.95, "Customers (end users)", "Adverse-action reasons and\nhow to improve their standing"),
    (9.0, 0.55, "Compliance, ESG & risk committee", "Is any group treated unfairly?\nDoes the model use proxies?"),
]
for (x, y, t, b), (_, my, *_r) in zip(stake, methods):
    box(x, y, 3.7, 1.2, t, b, "#FFFFFF", "#23395B")
    arrow(8.0, my + 0.6, 9.0, y + 0.6)
ax.text(6.75, 6.08, "XAI methods", ha="center", fontsize=11.5, weight="bold", color="#5B3FA0")
ax.text(10.85, 6.08, "Stakeholder and question answered", ha="center", fontsize=11.5, weight="bold", color="#23395B")
ax.text(3.85, 4.3, "Monitoring loop: drift in SHAP\nrankings triggers revalidation", ha="center", fontsize=8.5, style="italic", color="#5B6C84")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "xai_solution_workflow.png"), dpi=200)
print("ok")
