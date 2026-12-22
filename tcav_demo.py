"""Task 4 illustration: TCAV (Kim et al., 2018) on the credit MLP's 2nd hidden layer (64 units).

Concepts are defined by domain rules on the raw data; each CAV is the normal of a linear classifier that
separates concept examples from non-concept examples in activation space. TCAV score = share of true
defaulters whose default logit increases when activations move along the CAV.

Adapted procedure (differs from Kim et al., 2018): 20 runs per concept; each concept's 20 TCAV scores are
compared with 20 scores from random-vs-random CAVs by a two-sided Welch t-test (independent samples);
p-values are Holm-corrected over the 5 concept hypotheses; CAV quality is reported as accuracy on
held-out concept / non-concept examples not used to fit that CAV.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import ttest_ind
from sklearn.linear_model import LogisticRegression

from common import FEATURES, FIG, OUT, SEED, TARGET, load_artifacts, set_seed

set_seed()
tr, va, te, pre, model, thr = load_artifacts()
LAYER = 2
N_CONCEPT, N_RUNS = 250, 20
rng = np.random.default_rng(SEED)

util = tr["BILL_AMT1"] / tr["LIMIT_BAL"]
concepts = {
    "Chronic delinquency (late in all of Apr–Aug)": (tr[["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]] >= 1).all(1),
    "High credit utilisation (bill ≥ 90% of limit)": util >= 0.9,
    "Low repayment effort (paid < 3% of last bill)": (tr["BILL_AMT2"] > 1000) & (tr["PAY_AMT1"] < 0.03 * tr["BILL_AMT2"]),
    "Female client (demographic, bias check)": tr["SEX"] == 2,
    "Graduate-school education (demographic)": tr["EDUCATION"] == 1,
}


def acts(df):
    with torch.no_grad():
        return model.hidden(torch.tensor(pre.transform(df[FEATURES])), LAYER).numpy()


def from_hidden(h):
    """Rest of the network after hidden layer 2 (eval mode)."""
    for m in list(model.body)[3 * LAYER:]:
        h = m(h)
    return model.head(h)


# gradients of the default logit w.r.t. layer-2 activations for true defaulters in the test set
Xk = te[te[TARGET] == 1]
H = torch.tensor(acts(Xk), requires_grad=True)
from_hidden(H).sum().backward()
G = H.grad.numpy()


def cav(pos_df, neg_df, seed):
    A = np.vstack([acts(pos_df), acts(neg_df)])
    y = np.r_[np.ones(len(pos_df)), np.zeros(len(neg_df))]
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(A, y)
    v = clf.coef_[0]
    return v / np.linalg.norm(v), clf


def tcav_score(v):
    return float(np.mean(G @ v > 0))


res, rand_scores = {}, []
for r in range(N_RUNS):
    a = tr.sample(N_CONCEPT, random_state=1000 + r)
    b = tr.sample(N_CONCEPT, random_state=2000 + r)
    v, _ = cav(a, b, r)
    rand_scores.append(tcav_score(v))
for name, mask in concepts.items():
    pos_pool = tr[mask]
    neg_pool = tr[~mask]
    scores, accs, hacc = [], [], []
    for r in range(N_RUNS):
        pos = pos_pool.sample(min(N_CONCEPT, len(pos_pool)), random_state=r)
        neg = neg_pool.sample(N_CONCEPT, random_state=3000 + r)
        v, clf = cav(pos, neg, r)
        scores.append(tcav_score(v))
        accs.append(clf.score(np.vstack([acts(pos), acts(neg)]), np.r_[np.ones(len(pos)), np.zeros(len(neg))]))
        # held-out CAV accuracy on examples not used to fit this CAV
        hp = pos_pool.drop(pos.index).sample(min(N_CONCEPT, len(pos_pool) - len(pos)), random_state=5000 + r)
        hn = neg_pool.drop(neg.index).sample(N_CONCEPT, random_state=6000 + r)
        hacc.append(clf.score(np.vstack([acts(hp), acts(hn)]), np.r_[np.ones(len(hp)), np.zeros(len(hn))]))
    t = ttest_ind(scores, rand_scores, equal_var=False)
    res[name] = {"n_concept_pool": int(mask.sum()), "tcav_mean": float(np.mean(scores)), "tcav_sd": float(np.std(scores)),
                 "cav_accuracy_train": float(np.mean(accs)), "cav_accuracy_heldout": float(np.mean(hacc)),
                 "p_vs_random": float(t.pvalue)}
# Holm step-down correction over the concept hypotheses
names_ = list(concepts)
order = np.argsort([res[n]["p_vs_random"] for n in names_])
m, running = len(names_), 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, (m - rank) * res[names_[idx]]["p_vs_random"])
    running = max(running, adj)
    res[names_[idx]]["p_holm"] = float(running)
res["_random"] = {"tcav_mean": float(np.mean(rand_scores)), "tcav_sd": float(np.std(rand_scores))}
res["_setup"] = {"layer": LAYER, "n_defaulters_test": int(len(Xk)), "n_per_set": N_CONCEPT, "runs": N_RUNS,
                 "test": "two-sided Welch t-test, concept TCAV scores vs random-vs-random CAV scores",
                 "correction": "Holm over " + str(len(concepts)) + " concept hypotheses"}
with open(os.path.join(OUT, "tcav_results.json"), "w") as f:
    json.dump(res, f, indent=2)

names = list(concepts)
fig, ax = plt.subplots(figsize=(9, 3.8))
m_ = [res[n]["tcav_mean"] for n in names]
s_ = [res[n]["tcav_sd"] for n in names]
cols = ["#E45756" if res[n]["p_holm"] < 0.01 else "#BBBBBB" for n in names]
ax.barh(names[::-1], m_[::-1], xerr=s_[::-1], color=cols[::-1], capsize=3)
ax.axvline(res["_random"]["tcav_mean"], color="black", ls="--", lw=1, label=f"random CAVs ({res['_random']['tcav_mean']:.2f})")
ax.axvline(0.5, color="grey", ls=":", lw=1)
ax.set_xlim(0, 1)
ax.set_xlabel("TCAV score for class 'default' (share of defaulters whose risk rises along the concept)")
ax.set_title(f"TCAV, MLP hidden layer {LAYER}: red = Holm-adjusted p < 0.01 vs random CAVs ({N_RUNS} runs)", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "tcav_concepts.png"), dpi=200)
plt.close()
print(json.dumps(res, indent=1))
