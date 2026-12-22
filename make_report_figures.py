"""Report figures in the template's layout: Figure 2.2 (training curves) and Figure 2.3 (test-set evaluation)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from common import FEATURES, FIG, OUT, SEED, TARGET, load_artifacts, set_seed

set_seed()
tr, va, te, pre, model, thr = load_artifacts()
M = json.load(open(os.path.join(OUT, "metrics.json")))
Xtr, Xte = pre.transform(tr[FEATURES]), pre.transform(te[FEATURES])
ytr, yte = tr[TARGET].values, te[TARGET].values

# Figure 2.2: training curves
h = M["history"]; ep = [r["epoch"] for r in h]; best = M["training"]["best_epoch"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(ep, [r["train_loss"] for r in h], "o-", ms=3, color="#4C78A8")
ax[0].set_title("Training loss (weighted BCE)", fontsize=10); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
ax[1].plot(ep, [r["val_auc"] for r in h], "o-", ms=3, color="#E45756")
ax[1].set_title("Validation ROC-AUC (early-stopping criterion)", fontsize=10); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("ROC-AUC")
for a in ax:
    a.axvline(best, ls="--", color="grey", lw=1)
ax[1].annotate(f"best epoch {best}\n(AUC {M['training']['best_val_auc']:.3f})", (best, M["training"]["best_val_auc"]),
               xytext=(best + 2, M["training"]["best_val_auc"] - 0.008), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
ax[1].text(len(ep), min(r["val_auc"] for r in h), f"stopped after {len(ep)} epochs\n(patience 10)", fontsize=8, ha="right", va="bottom")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "training_curves.png"), dpi=200); plt.close()

# Figure 2.3: test-set evaluation
with torch.no_grad():
    pte = torch.sigmoid(model(torch.tensor(Xte))).numpy().ravel()
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
hgb = HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced").fit(Xtr, ytr)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [0.8, 1, 1]})
cm = np.array(M["test"]["mlp"]["confusion"])
ax[0].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["Pred: no default", "Pred: default"], fontsize=8)
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["True: no default", "True: default"], fontsize=8)
ax[0].set_title(f"(a) DNN confusion matrix, threshold {thr:.3f}", fontsize=10)
for name, p, c in [("DNN (MLP)", pte, "#E45756"), ("Logistic regression", lr.predict_proba(Xte)[:, 1], "#4C78A8"),
                   ("Gradient boosting", hgb.predict_proba(Xte)[:, 1], "#54A24B")]:
    f, t, _ = roc_curve(yte, p)
    ax[1].plot(f, t, color=c, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
ax[1].plot([0, 1], [0, 1], ":", color="grey"); ax[1].legend(fontsize=8, loc="lower right")
ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate"); ax[1].set_title("(b) ROC curves, test set", fontsize=10)
fr, mp = calibration_curve(yte, pte, n_bins=10, strategy="quantile")
ax[2].plot(mp, fr, "o-", color="#E45756", label="DNN"); ax[2].plot([0, 1], [0, 1], ":", color="grey", label="perfect calibration")
ax[2].set_xlabel("Mean predicted probability"); ax[2].set_ylabel("Observed default rate"); ax[2].legend(fontsize=8)
ax[2].set_title("(c) Calibration, test set (deciles)", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "test_evaluation.png"), dpi=200); plt.close()
print("saved")
