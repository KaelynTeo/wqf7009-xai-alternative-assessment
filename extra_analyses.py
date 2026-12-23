"""Additional analyses requested by the report template (run after train_model.py, explain_shap.py, explain_dice.py).

1. Train / validation / test metrics of the DNN and of simple baselines (template Table 2.5).
2. Hyperparameter sensitivity check: alternative widths, dropout rates and learning rates scored on the
   validation set only. The deployed model is NOT replaced; the check shows whether the chosen
   configuration is competitive.
3. BEExAI-style faithfulness metrics for DeepSHAP: comprehensiveness and sufficiency (AOPC over k = 1..5),
   against a random feature order.
4. Agreement between the two XAI methods: do DiCE counterfactuals change the features that DeepSHAP
   ranks as the client's main risk drivers?
"""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from common import FEATURES, FIG, MLP, OUT, SEED, TARGET, Preprocessor, load_artifacts, set_seed

torch.set_num_threads(2)
set_seed()
tr, va, te, pre, model, thr = load_artifacts()
Xtr, Xva, Xte = (pre.transform(d[FEATURES]) for d in (tr, va, te))
ytr, yva, yte = (d[TARGET].values.astype(np.float32) for d in (tr, va, te))
M = json.load(open(os.path.join(OUT, "metrics.json")))
res = {}


def proba(m, X):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(X))).numpy().ravel()


def logit_np(X):
    with torch.no_grad():
        return model(torch.tensor(X)).numpy().ravel()


def met(y, p, t):
    yh = (p >= t).astype(int)
    return {"accuracy": accuracy_score(y, yh), "precision": precision_score(y, yh, zero_division=0),
            "recall": recall_score(y, yh), "f1": f1_score(y, yh), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p)}


# ---------------------------------------------------------------- 1. split metrics
ths = np.linspace(0.05, 0.95, 181)
res["split_metrics"] = {"mlp": {s: met(y, proba(model, X), thr) for s, X, y in
                                [("train", Xtr, ytr), ("validation", Xva, yva), ("test", Xte, yte)]}}
assert abs(res["split_metrics"]["mlp"]["test"]["roc_auc"] - M["test"]["mlp"]["roc_auc"]) < 1e-9, "model mismatch"
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
t_lr = float(ths[int(np.argmax([f1_score(yva, lr.predict_proba(Xva)[:, 1] >= x) for x in ths]))])
res["split_metrics"]["logistic_regression"] = {s: met(y, lr.predict_proba(X)[:, 1], t_lr) for s, X, y in
                                               [("train", Xtr, ytr), ("validation", Xva, yva), ("test", Xte, yte)]}
res["split_metrics"]["logistic_regression"]["threshold"] = t_lr
res["split_metrics"]["majority_class_test"] = {"accuracy": float(1 - yte.mean()), "precision": 0.0, "recall": 0.0,
                                               "f1": 0.0, "roc_auc": 0.5, "pr_auc": float(yte.mean())}

# ---------------------------------------------------------------- 2. hyperparameter sensitivity
def train_cfg(hidden, p_drop, lr_):
    set_seed()
    m = MLP(Xtr.shape[1], hidden=hidden, p_drop=p_drop)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - ytr.mean()) / ytr.mean()]))
    opt = torch.optim.Adam(m.parameters(), lr=lr_, weight_decay=1e-4)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr).unsqueeze(1)
    best, bad, best_ep = -1, 0, 0
    for ep in range(1, 101):
        m.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            lossf(m(Xt[idx]), yt[idx]).backward()
            opt.step()
        auc = roc_auc_score(yva, proba(m, Xva))
        if auc > best + 1e-4:
            best, bad, best_ep = auc, 0, ep
        else:
            bad += 1
            if bad >= 10:
                break
    return best, best_ep, int(sum(p.numel() for p in m.parameters()))


grid = [((64, 32, 16), 0.2, 1e-3), ((128, 64, 32), 0.2, 1e-3), ((256, 128, 64), 0.2, 1e-3),
        ((128, 64, 32), 0.1, 1e-3), ((128, 64, 32), 0.3, 1e-3),
        ((128, 64, 32), 0.2, 5e-4), ((128, 64, 32), 0.2, 3e-3), ((128, 64), 0.2, 1e-3)]
sens = []
t0 = time.time()
for h, d, l in grid:
    auc, ep, n = train_cfg(h, d, l)
    sens.append({"hidden": list(h), "dropout": d, "lr": l, "best_val_auc": auc, "best_epoch": ep, "n_params": n,
                 "chosen": (h, d, l) == ((128, 64, 32), 0.2, 1e-3)})
    print("sens", h, d, l, round(auc, 4), ep, flush=True)
res["sensitivity"] = {"configs": sens, "seconds": time.time() - t0,
                      "reference_reproduces_saved_model": abs([s for s in sens if s["chosen"]][0]["best_val_auc"]
                                                              - M["training"]["best_val_auc"]) < 1e-6}

# ---------------------------------------------------------------- 3. comprehensiveness / sufficiency
rng = np.random.default_rng(SEED)
bg_idx = rng.choice(len(Xtr), 200, replace=False)          # same draws as explain_shap.py
ex_idx = np.sort(rng.choice(len(Xte), 1000, replace=False))
SV = np.load(os.path.join(OUT, "shap_values_test1000.npy"))
XE = Xte[ex_idx]
prob = 1 / (1 + np.exp(-logit_np(XE)))
flag = np.where(prob >= thr)[0][:300]
mu_t = Xtr.mean(0)
K = 5
rr = np.random.default_rng(SEED + 1)


def curves(order_fn):
    comp, suff = [], []
    for i in flag:
        order = order_fn(i)
        p0 = prob[i]
        c, s = [], []
        for k in range(1, K + 1):
            xr = XE[i].copy()          # remove top-k
            for f in order[:k]:
                xr[pre.groups[FEATURES[f]]] = mu_t[pre.groups[FEATURES[f]]]
            xk = mu_t.copy()           # keep only top-k
            for f in order[:k]:
                xk[pre.groups[FEATURES[f]]] = XE[i][pre.groups[FEATURES[f]]]
            c.append(p0 - 1 / (1 + np.exp(-logit_np(xr[None])[0])))
            s.append(p0 - 1 / (1 + np.exp(-logit_np(xk[None])[0])))
        comp.append(c); suff.append(s)
    return np.array(comp), np.array(suff)


c_shap, s_shap = curves(lambda i: np.argsort(-SV[i]))
rand = [curves(lambda i: rr.permutation(len(FEATURES))) for _ in range(5)]
c_rand, s_rand = np.mean([r[0] for r in rand], 0), np.mean([r[1] for r in rand], 0)
res["faithfulness"] = {"n_flagged": int(len(flag)), "k_max": K,
                       "comprehensiveness_aopc_shap": float(c_shap.mean()), "comprehensiveness_aopc_random": float(c_rand.mean()),
                       "sufficiency_aopc_shap": float(s_shap.mean()), "sufficiency_aopc_random": float(s_rand.mean()),
                       "comprehensiveness_by_k_shap": c_shap.mean(0).tolist(), "comprehensiveness_by_k_random": c_rand.mean(0).tolist(),
                       "sufficiency_by_k_shap": s_shap.mean(0).tolist(), "sufficiency_by_k_random": s_rand.mean(0).tolist()}

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
k = np.arange(1, K + 1)
ax[0].plot(k, c_shap.mean(0), "o-", color="#E45756", label=f"DeepSHAP order (AOPC {c_shap.mean():.3f})")
ax[0].plot(k, c_rand.mean(0), "o-", color="grey", label=f"Random order (AOPC {c_rand.mean():.3f})")
ax[0].set_title("Comprehensiveness: drop in p(default) when top-k removed\n(higher = more faithful)", fontsize=9)
ax[1].plot(k, s_shap.mean(0), "o-", color="#E45756", label=f"DeepSHAP order (AOPC {s_shap.mean():.3f})")
ax[1].plot(k, s_rand.mean(0), "o-", color="grey", label=f"Random order (AOPC {s_rand.mean():.3f})")
ax[1].set_title("Sufficiency: drop in p(default) when only top-k kept\n(lower = more faithful)", fontsize=9)
for a in ax:
    a.set_xlabel("k (features)"); a.set_ylabel("mean change in p(default)"); a.legend(fontsize=8); a.set_xticks(k)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "shap_comprehensiveness_sufficiency.png"), dpi=200)
plt.close()

# ---------------------------------------------------------------- 4. SHAP-DiCE agreement
ACT = ["PAY_0", "PAY_AMT1", "BILL_AMT1"]   # current-cycle actionable features (see explain_dice.py)
agree = {}
for meth in ("genetic", "random"):
    # DiCE "row" indexes the 1,000 SHAP-explained test clients, so their saved DeepSHAP values are reused
    cf = pd.read_csv(os.path.join(OUT, f"dice_{meth}_all_counterfactuals.csv"))
    rows = sorted(cf["row"].unique())
    sv = pd.DataFrame(SV[rows], columns=FEATURES, index=rows)
    hit, pos_share, expect = [], [], []
    for _, r in cf.iterrows():
        changed = [f for f in ACT if abs(r[f"d_{f}"]) > 1e-9]
        s = sv.loc[r["row"], ACT]
        top = s.idxmax()
        hit.append(top in changed)
        pos_share.append(np.mean([s[f] > 0 for f in changed]))
        expect.append(len(changed) / len(ACT))
    freq = {f: float((cf[f"d_{f}"].abs() > 1e-9).mean()) for f in ACT}
    gimp = np.abs(SV).mean(0)
    from scipy.stats import spearmanr
    agree[meth] = {"n_cf": int(len(cf)), "n_clients": int(len(rows)), "change_frequency": freq,
                   "spearman_change_freq_vs_global_mean_abs_shap": float(spearmanr([gimp[FEATURES.index(f)] for f in ACT], [freq[f] for f in ACT])[0]),
                   "top_actionable_shap_feature_changed": float(np.mean(hit)),
                   "chance_level_if_changes_random": float(np.mean(expect)),
                   "share_changed_features_with_positive_shap": float(np.mean(pos_share))}
res["agreement"] = agree

# ---------------------------------------------------------------- 5. recourse coverage across both searches
MARGIN_T = thr - 0.05
qm = {m: pd.read_csv(os.path.join(OUT, f"dice_{m}_query_metrics.csv")).set_index("row") for m in ("genetic", "random")}
rows_q = qm["genetic"].index
# strict-margin coverage: a client counts only if at least one counterfactual has p(default) <= threshold - 0.05
strict = {m: set(pd.read_csv(os.path.join(OUT, f"dice_{m}_all_counterfactuals.csv")).query("p_cf <= @MARGIN_T")["row"])
          for m in ("genetic", "random")}
g_found = pd.Series(rows_q.isin(list(strict["genetic"])), index=rows_q)
r_found = pd.Series(rows_q.isin(list(strict["random"])), index=rows_q)
best_ok = qm["genetic"]["p_best_case"] <= MARGIN_T
any_ok = g_found | r_found | best_ok
res["coverage"] = {"n_clients": int(len(rows_q)), "genetic_found": int(g_found.sum()), "random_found": int(r_found.sum()),
                   "best_case_reaches_target": int(best_ok.sum()), "best_case_misses_target": int((~best_ok).sum()),
                   "found_by_search_but_best_case_misses": int(((g_found | r_found) & ~best_ok).sum()),
                   "no_result_any_method": int((~any_ok).sum()), "no_result_any_method_share": float((~any_ok).mean())}

with open(os.path.join(OUT, "extra_results.json"), "w") as f:
    json.dump(res, f, indent=2, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "sensitivity"}, indent=1, default=float)[:4000])
