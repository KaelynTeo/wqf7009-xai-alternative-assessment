"""Controlled prediction sweep (ceteris paribus / ICE) to test the non-monotonicity suggested by SHAP.

A SHAP value is relative to the background expectation, so a negative attribution alone does not show
that a *longer* delay lowers risk. Here each repayment-status feature is set to every value 0..8 while
all other inputs are held fixed, and the model's default logit is recorded.
"""
import json
import os

import numpy as np
import torch

from common import FEATURES, OUT, load_artifacts, set_seed

set_seed()
tr, va, te, pre, model, thr = load_artifacts()
S = json.load(open(os.path.join(OUT, "shap_results.json")))
GRID = list(range(0, 9))


def logits(df):
    with torch.no_grad():
        return model(torch.tensor(pre.transform(df[FEATURES]))).numpy().ravel()


def sweep(df, feat):
    out = []
    for v in GRID:
        d = df.copy()
        d[feat] = v
        out.append(logits(d))
    return np.vstack(out)  # (len(GRID), n)


res = {"grid": GRID}
# 1) Case A: vary PAY_2 with every other input fixed
caseA = te.iloc[[S["cases"]["A_high_risk_correct"]["test_row"]]]
L = sweep(caseA, "PAY_2")[:, 0]
res["caseA_PAY_2"] = {"observed_PAY_0": int(caseA["PAY_0"].iloc[0]), "observed_PAY_2": int(caseA["PAY_2"].iloc[0]),
                      "logit": [float(x) for x in L], "prob": [float(1 / (1 + np.exp(-x))) for x in L],
                      "logit_drop_6_to_7": float(L[7] - L[6]), "max_logit_at": int(GRID[int(np.argmax(L))])}
# 2) All test clients: share whose logit falls when a status increases by one month (ICE curves)
for feat in ["PAY_0", "PAY_2"]:
    M = sweep(te, feat)
    dec = (np.diff(M, axis=0) < 0).mean(1)  # per step k -> k+1
    res[f"ice_{feat}"] = {"mean_logit": [float(x) for x in M.mean(1)],
                          "share_clients_logit_decreases_step": {f"{GRID[i]}->{GRID[i+1]}": float(dec[i]) for i in range(len(dec))}}
with open(os.path.join(OUT, "monotonicity_results.json"), "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=1))
