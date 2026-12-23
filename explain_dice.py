"""Task 3 (counterfactuals): DiCE on the MLP + quantitative evaluation.

DiCE (Mothilal et al., 2020) searches for diverse, small changes to actionable features that move a
flagged client below the default threshold. Immutable/protected features are never changed.
"""
import json
import os
import time
import warnings

import signal

import dice_ml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import FEATURES, FIG, LABELS, OUT, SEED, TARGET, ProbaWrapper, load_artifacts, set_seed

warnings.filterwarnings("ignore")
set_seed()
torch.set_num_threads(2)
tr, va, te, pre, model, thr = load_artifacts()
clf = ProbaWrapper(pre, model)

MARGIN = 0.05  # counterfactual must land at least 5 points below the decision threshold
STOP = float(1 - thr + MARGIN)  # DiCE: required probability of the desired class (no default)
# Decision-time assumption: the client is scored during the September billing cycle, before the payment is due.
# Only current-cycle fields can still change: whether September ends delinquent (PAY_0), the September payment
# (PAY_AMT1) and the September balance (BILL_AMT1). August and earlier payments/statuses are recorded history.
ACTIONABLE = ["PAY_0", "PAY_AMT1", "BILL_AMT1"]
IMMUTABLE = [f for f in FEATURES if f not in ACTIONABLE]
P99 = tr[FEATURES].quantile(0.99)
MAD = (tr[FEATURES] - tr[FEATURES].median()).abs().median().replace(0, 1.0)
MAD = MAD.where(MAD > 0, tr[FEATURES].std())

d = dice_ml.Data(dataframe=tr[FEATURES + [TARGET]], continuous_features=FEATURES, outcome_name=TARGET)
m = dice_ml.Model(model=clf, backend="sklearn", model_type="classifier")
METHOD = os.environ.get("DICE_METHOD", "random")
exp = dice_ml.Dice(d, m, method=METHOD)

# queries: flagged clients from the same 1,000 test clients explained by SHAP
rows = pd.read_csv(os.path.join(OUT, "shap_explained_rows.csv"))
shap_res = json.load(open(os.path.join(OUT, "shap_results.json")))
flag = rows[rows["prob"] >= thr]
case_rows = [shap_res["cases"][c]["row"] for c in ("C_borderline", "A_high_risk_correct")]
N_Q = int(os.environ.get('N_Q', 40))
q_idx = list(dict.fromkeys(case_rows + list(flag.sample(80, random_state=SEED).index)))[:N_Q]


def ranges(x):
    r, vary = {}, []
    if x["PAY_0"] > -1:
        r["PAY_0"] = [-1, float(x["PAY_0"])]; vary.append("PAY_0")
    hi = float(max(P99["PAY_AMT1"], x["PAY_AMT1"] + 1))
    r["PAY_AMT1"] = [float(x["PAY_AMT1"]), hi]; vary.append("PAY_AMT1")
    if x["BILL_AMT1"] > 0:
        r["BILL_AMT1"] = [0.0, float(x["BILL_AMT1"])]; vary.append("BILL_AMT1")
    return r, vary


def dist(a, b):
    return float(np.sum(np.abs(a[FEATURES].values.astype(float) - b[FEATURES].values.astype(float)) / MAD[FEATURES].values))


# plausibility reference: nearest-neighbour distance among real non-defaulters (transformed space)
from sklearn.neighbors import NearestNeighbors
Ztr0 = pre.transform(tr[tr[TARGET] == 0][FEATURES])
nn = NearestNeighbors(n_neighbors=2).fit(Ztr0)
ref = np.median(nn.kneighbors(Ztr0[:2000])[0][:, 1])

HAS_ALARM = hasattr(signal, "SIGALRM")
results, all_cfs, t0 = [], [], time.time()
for k_q, qi in enumerate(q_idx):
    tq = time.time()
    x = rows.loc[[qi], FEATURES].astype(float)
    pr, vary = ranges(x.iloc[0])
    if HAS_ALARM:  # per-query time budget (Unix only; on native Windows queries run without a cap)
        signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError()))
        signal.alarm(90)
    try:
        cf = exp.generate_counterfactuals(x, total_CFs=3, desired_class=0, features_to_vary=vary,
                                          permitted_range=pr, stopping_threshold=STOP, verbose=False)
        cfs = cf.cf_examples_list[0].final_cfs_df
    except (Exception, TimeoutError):  # DiCE raises if nothing found; or time budget exceeded
        cfs = None
    if HAS_ALARM:
        signal.alarm(0)
    p0 = clf.predict_proba(x)[0, 1]
    best = x.copy()  # most favourable values of every actionable feature within its permitted range
    for f, (lo, hi) in pr.items():
        best[f] = lo if f in ("PAY_0", "BILL_AMT1") else hi
    p_best = float(clf.predict_proba(best)[0, 1])
    print(f'query {k_q + 1}/{len(q_idx)} row {qi} found={cfs is not None and len(cfs) > 0} {time.time() - tq:.1f}s', flush=True)
    if cfs is None or len(cfs) == 0:
        results.append({"row": int(qi), "p0": p0, "n_cf": 0, "p_best_case": p_best})
        continue
    cfs = cfs[FEATURES].astype(float).round(0)
    pc = clf.predict_proba(cfs)[:, 1]
    changed = (np.abs(cfs.values - x.values) > 0.5)
    dists = [dist(cfs.iloc[[j]], x) for j in range(len(cfs))]
    pair = [dist(cfs.iloc[[a]], cfs.iloc[[b]]) for a in range(len(cfs)) for b in range(a + 1, len(cfs))]
    nnd = nn.kneighbors(pre.transform(cfs))[0][:, 0]
    results.append({"row": int(qi), "p0": p0, "n_cf": int(len(cfs)), "p_best_case": p_best,
                    "validity_thr": float(np.mean(pc < thr)), "validity_margin": float(np.mean(pc <= thr - MARGIN)),
                    "mean_p_cf": float(pc.mean()), "sparsity_changed": float(changed.sum(1).mean()),
                    "proximity_mad_l1": float(np.mean(dists)), "diversity_mad_l1": float(np.mean(pair)) if pair else 0.0,
                    "immutable_violations": int(changed[:, [FEATURES.index(f) for f in IMMUTABLE]].sum()),
                    "plausibility_nn_ratio": float(np.median(nnd) / ref)})
    for j in range(len(cfs)):
        all_cfs.append({"row": int(qi), "cf": j, "p_cf": float(pc[j]),
                        **{f"d_{f}": float(cfs.iloc[j][f] - x.iloc[0][f]) for f in ACTIONABLE}})
    if qi in case_rows:
        tab = pd.concat([x.assign(**{"p(default)": p0}), cfs.assign(**{"p(default)": pc})])
        tab.index = ["Original"] + [f"CF {j + 1}" for j in range(len(cfs))]
        tab.to_csv(os.path.join(OUT, f"dice_{METHOD}_case_row{qi}.csv"))
secs = time.time() - t0
R = pd.DataFrame(results)
C = pd.DataFrame(all_cfs)
R.to_csv(os.path.join(OUT, f"dice_{METHOD}_query_metrics.csv"), index=False)
C.to_csv(os.path.join(OUT, f"dice_{METHOD}_all_counterfactuals.csv"), index=False)
ok = R[R["n_cf"] > 0]

freq = {f: float((C[f"d_{f}"].abs() > 0.5).mean()) for f in ACTIONABLE}
med_change = {f: float(C.loc[C[f"d_{f}"].abs() > 0.5, f"d_{f}"].median()) if (C[f"d_{f}"].abs() > 0.5).any() else 0.0 for f in ACTIONABLE}
summary = {"method": f"DiCE {METHOD}", "n_queries": int(len(R)), "seconds": secs, "found_rate": float((R["n_cf"] > 0).mean()),
           "cfs_total": int(len(C)), "validity_at_threshold": float(ok["validity_thr"].mean()),
           "validity_with_margin": float(ok["validity_margin"].mean()), "target_p_default_max": float(thr - MARGIN), "mean_features_changed": float(ok["sparsity_changed"].mean()),
           "mean_proximity_mad_l1": float(ok["proximity_mad_l1"].median()), "mean_diversity_mad_l1": float(ok["diversity_mad_l1"].median()),
           "immutable_violations": int(ok["immutable_violations"].sum()),
           "plausibility_nn_ratio_median": float(ok["plausibility_nn_ratio"].median()),
           "change_frequency": freq, "median_change_when_changed": med_change,
           "case_rows": case_rows, "threshold": thr, "actionable": ACTIONABLE}
# no-recourse clients
summary["no_recourse_rows"] = [int(r) for r in R.loc[R["n_cf"] == 0, "row"]]
summary["feasible_rate_best_case"] = float((R["p_best_case"] <= thr - MARGIN).mean())
summary["not_found_but_feasible"] = int(((R["n_cf"] == 0) & (R["p_best_case"] <= thr - MARGIN)).sum())
summary["median_p0"] = float(R["p0"].median())
with open(os.path.join(OUT, f"dice_{METHOD}_results.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
fs = sorted(freq, key=freq.get)
ax[0].barh([LABELS[f] for f in fs], [freq[f] for f in fs], color="#54A24B")
ax[0].set_xlabel("share of counterfactuals that change the feature")
ax[0].set_title(f"Which actionable features DiCE changes ({len(C)} CFs, {len(ok)} clients)", fontsize=10)
ax[1].hist([C["p_cf"]], bins=20, color="#54A24B")
ax[1].axvline(thr, color="black", ls="--", label=f"decision threshold {thr:.2f}")
ax[1].set_xlabel("p(default) after counterfactual change"); ax[1].set_ylabel("count")
ax[1].set_title("Counterfactual predictions (all must fall left of threshold)", fontsize=10)
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, f"dice_{METHOD}_summary.png"), dpi=200)
plt.close()


def money(v):
    return f"{v:,.0f}"


for qi in case_rows:
    p = os.path.join(OUT, f"dice_{METHOD}_case_row{qi}.csv")
    if not os.path.exists(p):
        continue
    tab = pd.read_csv(p, index_col=0)
    show = ACTIONABLE + ["LIMIT_BAL", "PAY_2", "p(default)"]
    cell = []
    for idx, r in tab.iterrows():
        row = []
        for f in show:
            v = r[f]
            txt = f"{v:.2f}" if f == "p(default)" else (str(int(v)) if f.startswith("PAY_") and "AMT" not in f else money(v))
            if idx != "Original" and f != "p(default)" and abs(v - tab.loc["Original", f]) > 0.5:
                txt += " *"
            row.append(txt)
        cell.append(row)
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(cell) + 0.9))
    ax.axis("off")
    t = ax.table(cellText=cell, rowLabels=list(tab.index), colLabels=show, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
    for (i, j), c in t.get_celld().items():
        if i == 0:
            c.set_facecolor("#23395B"); c.set_text_props(color="white", weight="bold")
        elif "*" in c.get_text().get_text():
            c.set_facecolor("#DFF0D8")
    ax.set_title(f"DiCE ({METHOD}) counterfactuals for test client (row {qi}); * = changed (green)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"dice_{METHOD}_case_row{qi}.png"), dpi=200)
    plt.close()

print(json.dumps(summary, indent=1, default=float))
