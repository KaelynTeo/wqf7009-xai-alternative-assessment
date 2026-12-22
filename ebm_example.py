"""Task 4 illustration: an interpretable complex model (Explainable Boosting Machine, a GA2M)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

from common import FEATURES, FIG, LABELS, OUT, SEED, TARGET, clean, load_raw, split

tr, va, te = split(clean(load_raw()))
ebm = ExplainableBoostingClassifier(random_state=SEED, n_jobs=2).fit(tr[FEATURES], tr[TARGET])
auc = roc_auc_score(te[TARGET], ebm.predict_proba(te[FEATURES])[:, 1])
g = ebm.explain_global()
names = ebm.term_names_
imp = dict(zip(names, ebm.term_importances()))
inter = [n for n in names if " & " in n]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, f in zip(ax, ["PAY_0", "LIMIT_BAL", "SEX"]):
    i = names.index(f)
    d = g.data(i)
    x, y = np.asarray(d["names"]), np.asarray(d["scores"])
    if f == "SEX":  # binary feature: two bins
        a.bar(["male", "female"], y[:2], color="#5B3FA0")
    elif len(x) == len(y) + 1:  # continuous bins: plot as step function
        a.step(x[:-1], y, where="post", color="#5B3FA0")
        a.set_xscale("symlog", linthresh=1) if f == "LIMIT_BAL" else None
    else:
        a.bar([str(v) for v in x], y, color="#5B3FA0")
    a.axhline(0, color="grey", lw=0.7)
    a.set_title(f"EBM shape function: {f}", fontsize=10)
    a.set_xlabel(LABELS[f]); a.set_ylabel("contribution to log-odds")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "ebm_shape_functions.png"), dpi=200)
plt.close()
res = {"test_auc": float(auc), "n_terms": len(names), "n_interactions": len(inter),
       "top_terms": sorted(((k, float(v)) for k, v in imp.items()), key=lambda t: -t[1])[:10],
       "interactions": inter}
with open(os.path.join(OUT, "ebm_results.json"), "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=1))
