"""Task 2: dataset description, DNN training and evaluation (+ reference baselines)."""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)

from common import FEATURES, FIG, MLP, OUT, SEED, TARGET, Preprocessor, clean, load_raw, set_seed, split

set_seed()
torch.set_num_threads(2)
raw = load_raw()
df = clean(raw)
tr, va, te = split(df)

# ---------------- dataset description ----------------
desc = {
    "n_rows": int(len(df)), "n_features": len(FEATURES), "default_rate": float(df[TARGET].mean()),
    "missing_values": int(raw.isna().sum().sum()),
    "undocumented_codes": {"EDUCATION_0_5_6": int(raw["EDUCATION"].isin([0, 5, 6]).sum()),
                           "MARRIAGE_0": int((raw["MARRIAGE"] == 0).sum())},
    "split": {"train": len(tr), "val": len(va), "test": len(te)},
    "split_default_rate": {k: float(v[TARGET].mean()) for k, v in {"train": tr, "val": va, "test": te}.items()},
}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].bar(["No default", "Default"], df[TARGET].value_counts().sort_index().values, color=["#4C78A8", "#E45756"])
ax[0].set_title("Class balance (n = 30,000)")
for i, v in enumerate(df[TARGET].value_counts().sort_index().values):
    ax[0].text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom", fontsize=9)
ax[0].set_ylim(0, 27000)
r = df.groupby("PAY_0")[TARGET].agg(["mean", "size"])
ax[1].bar(r.index.astype(int).astype(str), r["mean"], color="#E45756")
ax[1].set_title("Default rate by Sep repayment status (PAY_0)")
ax[1].set_xlabel("PAY_0 (-1 = pay duly; -2, 0 undocumented; 1–8 = months late; 9 = 9+ months)")
ax[1].set_ylabel("Default rate")
q = pd.qcut(df["LIMIT_BAL"], 10, duplicates="drop")
r2 = df.groupby(q, observed=True)[TARGET].mean()
ax[2].plot(range(len(r2)), r2.values, marker="o", color="#4C78A8")
ax[2].set_xticks(range(len(r2)))
ax[2].set_xticklabels([f"{int(i.right / 1000)}k" for i in r2.index], rotation=45, fontsize=8)
ax[2].set_title("Default rate by credit-limit decile")
ax[2].set_ylabel("Default rate")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "data_overview.png"), dpi=200)
plt.close()

# ---------------- preprocessing ----------------
pre = Preprocessor().fit(tr[FEATURES])
Xtr, Xva, Xte = (pre.transform(d[FEATURES]) for d in (tr, va, te))
ytr, yva, yte = (d[TARGET].values.astype(np.float32) for d in (tr, va, te))
with open(os.path.join(OUT, "preprocessor.json"), "w") as f:
    json.dump(pre.state(), f)

# ---------------- DNN training ----------------
model = MLP(Xtr.shape[1])
pos_weight = torch.tensor([(1 - ytr.mean()) / ytr.mean()])
lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr).unsqueeze(1)


def predict(m, X):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(X))).numpy().ravel()


hist, best, best_state, patience, bad = [], -1, None, 10, 0
t0 = time.time()
for ep in range(1, 101):
    model.train()
    perm = torch.randperm(len(Xtr_t))
    tot = 0.0
    for i in range(0, len(perm), 256):
        idx = perm[i:i + 256]
        opt.zero_grad()
        loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
        loss.backward()
        opt.step()
        tot += loss.item() * len(idx)
    pva = predict(model, Xva)
    auc = roc_auc_score(yva, pva)
    hist.append({"epoch": ep, "train_loss": tot / len(perm), "val_auc": auc})
    print(f"epoch {ep:3d}  train_loss {tot / len(perm):.4f}  val_auc {auc:.4f}", flush=True)
    if auc > best + 1e-4:
        best, best_state, bad = auc, {k: v.clone() for k, v in model.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= patience:
            break
train_secs = time.time() - t0
model.load_state_dict(best_state)
best_epoch = max(hist, key=lambda h: h["val_auc"])["epoch"]

# threshold: maximise F1 on validation (decision threshold is a business choice)
pva = predict(model, Xva)
ths = np.linspace(0.05, 0.95, 181)
f1s = [f1_score(yva, pva >= t) for t in ths]
thr = float(ths[int(np.argmax(f1s))])
torch.save({"state": model.state_dict(), "threshold": thr, "best_epoch": best_epoch}, os.path.join(OUT, "mlp.pt"))


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p, t):
    yh = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "ks": ks_stat(y, p),
            "brier": brier_score_loss(y, p), "accuracy": accuracy_score(y, yh), "precision": precision_score(y, yh),
            "recall": recall_score(y, yh), "f1": f1_score(y, yh), "specificity": tn / (tn + fp),
            "threshold": t, "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


pte = predict(model, Xte)
res = {"mlp": metrics(yte, pte, thr), "mlp_at_0.5": metrics(yte, pte, 0.5)}

# ---------------- reference baselines (context only) ----------------
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
hgb = HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced").fit(Xtr, ytr)
from interpret.glassbox import ExplainableBoostingClassifier
ebm = ExplainableBoostingClassifier(random_state=SEED, n_jobs=2).fit(tr[FEATURES], ytr)
for name, m, Xv, Xt in [("logistic_regression", lr, Xva, Xte), ("hist_gradient_boosting", hgb, Xva, Xte),
                        ("ebm", ebm, va[FEATURES], te[FEATURES])]:
    pv, pt = m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
    t = float(ths[int(np.argmax([f1_score(yva, pv >= x) for x in ths]))])
    res[name] = metrics(yte, pt, t)
ebm_imp = dict(zip(ebm.term_names_, [float(v) for v in ebm.term_importances()]))

# ---------------- fairness check on the DNN ----------------
yh = (pte >= thr).astype(int)
grp = {}
age_band = pd.cut(te["AGE"], [0, 29, 45, 100], labels=["<30", "30-45", ">45"])
for gname, g in [("SEX", te["SEX"].map({1.0: "male", 2.0: "female"})), ("AGE", age_band)]:
    grp[gname] = {}
    for v in g.dropna().unique():
        msk = (g == v).values
        yy, hh, pp = yte[msk], yh[msk], pte[msk]
        tn, fp, fn, tp = confusion_matrix(yy, hh, labels=[0, 1]).ravel()
        grp[gname][str(v)] = {"n": int(msk.sum()), "base_rate": float(yy.mean()), "flag_rate": float(hh.mean()),
                              "tpr": tp / (tp + fn), "fpr": fp / (fp + tn), "auc": roc_auc_score(yy, pp)}

out = {"dataset": desc, "training": {"epochs_run": len(hist), "best_epoch": best_epoch, "best_val_auc": best,
                                     "train_seconds": train_secs, "pos_weight": float(pos_weight),
                                     "architecture": f"23 raw features -> {Xtr.shape[1]} inputs -> 128 -> 64 -> 32 -> 1 (ReLU, dropout 0.2)",
                                     "n_params": int(sum(p.numel() for p in model.parameters()))},
       "history": hist, "test": res, "fairness": grp, "ebm_importance": ebm_imp}
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(out, f, indent=2, default=float)

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], label="train loss", color="#4C78A8")
a2 = ax[0].twinx()
a2.plot([h["epoch"] for h in hist], [h["val_auc"] for h in hist], label="val ROC-AUC", color="#E45756")
ax[0].axvline(best_epoch, ls="--", color="grey")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss"); a2.set_ylabel("validation ROC-AUC")
ax[0].set_title(f"Training (best epoch {best_epoch})")
for name, p, c in [("MLP (DNN)", pte, "#E45756"), ("Logistic reg.", lr.predict_proba(Xte)[:, 1], "#4C78A8"),
                   ("Gradient boosting", hgb.predict_proba(Xte)[:, 1], "#54A24B")]:
    fpr, tpr, _ = roc_curve(yte, p)
    ax[1].plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(yte, p):.3f}", color=c)
ax[1].plot([0, 1], [0, 1], ":", color="grey")
ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate"); ax[1].set_title("ROC curve (test)")
ax[1].legend(fontsize=8, loc="lower right")
fr, mp = calibration_curve(yte, pte, n_bins=10, strategy="quantile")
ax[2].plot(mp, fr, marker="o", color="#E45756", label="MLP")
ax[2].plot([0, 1], [0, 1], ":", color="grey")
ax[2].set_xlabel("Mean predicted probability"); ax[2].set_ylabel("Observed default rate")
ax[2].set_title("Calibration (test, deciles)")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "model_performance.png"), dpi=200)
plt.close()

cm = np.array(res["mlp"]["confusion"])
fig, ax = plt.subplots(figsize=(3.8, 3.4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred: no default", "Pred: default"], fontsize=8)
ax.set_yticks([0, 1]); ax.set_yticklabels(["True: no default", "True: default"], fontsize=8)
ax.set_title(f"MLP confusion matrix (threshold {thr:.2f})", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "confusion_matrix.png"), dpi=200)
plt.close()
print(json.dumps({k: {m: round(v, 4) for m, v in d.items() if isinstance(v, float)} for k, d in res.items()}, indent=1))
print("threshold", thr, "best_epoch", best_epoch)
