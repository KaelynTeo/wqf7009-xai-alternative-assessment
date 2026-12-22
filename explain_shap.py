"""Task 3 (feature importance): DeepSHAP on the MLP + quantitative evaluation.

DeepSHAP (Lundberg & Lee, 2017) explains the model's default *logit*, so attributions are additive
in log-odds: logit(x) = E[logit] + sum_i phi_i. One-hot columns are summed back to raw features.
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr

from common import FEATURES, FIG, LABELS, MLP, OUT, SEED, TARGET, ProbaWrapper, load_artifacts, set_seed

warnings.filterwarnings("ignore")
set_seed()
torch.set_num_threads(2)
tr, va, te, pre, model, thr = load_artifacts()
rng = np.random.default_rng(SEED)

Xtr, Xte = pre.transform(tr[FEATURES]), pre.transform(te[FEATURES])
bg_idx = rng.choice(len(Xtr), 200, replace=False)
BG = torch.tensor(Xtr[bg_idx])
N_EXPL = 1000
ex_idx = np.sort(rng.choice(len(Xte), N_EXPL, replace=False))
XE = Xte[ex_idx]
te_e = te.iloc[ex_idx].reset_index(drop=True)


def logit(m, X):
    with torch.no_grad():
        return m(torch.tensor(X)).numpy().ravel()


def deepshap(m, X, bg=BG):
    e = shap.DeepExplainer(m, bg)
    v = e.shap_values(torch.tensor(X), check_additivity=False)
    v = np.asarray(v).reshape(len(X), -1)
    base = float(np.ravel(e.expected_value)[0])
    return v, base


def to_raw(v):
    """Sum transformed-column attributions back to the 23 raw features."""
    return np.stack([v[:, pre.groups[f]].sum(1) for f in FEATURES], 1)


sv_t, base = deepshap(model, XE)
SV = to_raw(sv_t)
lg = logit(model, XE)
add_err = np.abs(base + SV.sum(1) - lg)
np.save(os.path.join(OUT, "shap_values_test1000.npy"), SV)
te_e.assign(logit=lg, prob=1 / (1 + np.exp(-lg)), test_row=ex_idx).to_csv(os.path.join(OUT, "shap_explained_rows.csv"), index=False)

# ---------------- global importance ----------------
imp = pd.Series(np.abs(SV).mean(0), index=FEATURES).sort_values(ascending=False)
imp_signed = pd.Series(SV.mean(0), index=FEATURES)

fig, ax = plt.subplots(figsize=(7, 6))
top = imp.iloc[:15][::-1]
ax.barh([LABELS[f] for f in top.index], top.values, color="#E45756")
ax.set_xlabel("mean |SHAP value| (log-odds of default)")
ax.set_title("DeepSHAP global importance (1,000 test clients)", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "shap_global_bar.png"), dpi=200)
plt.close()

plt.figure()
shap.summary_plot(SV, te_e[FEATURES].values, feature_names=[LABELS[f] for f in FEATURES], max_display=15, show=False, plot_size=(8, 6.5))
plt.title("DeepSHAP beeswarm (1,000 test clients)", fontsize=10, loc="left")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "shap_beeswarm.png"), dpi=200)
plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a, f in zip(ax, ["PAY_0", "LIMIT_BAL", "PAY_AMT1"]):
    xv = te_e[f].values
    sc = a.scatter(xv, SV[:, FEATURES.index(f)], c=te_e["PAY_2"].values, cmap="coolwarm", s=8, alpha=0.7)
    if f != "PAY_0":
        a.set_xscale("symlog", linthresh=1000)
    a.axhline(0, color="grey", lw=0.7)
    a.set_xlabel(LABELS[f]); a.set_ylabel("SHAP (log-odds)")
    a.set_title(f"Dependence: {f}")
cb = fig.colorbar(sc, ax=ax, fraction=0.02)
cb.set_label("PAY_2 (Aug status)")
plt.savefig(os.path.join(FIG, "shap_dependence.png"), dpi=200, bbox_inches="tight")
plt.close()

# ---------------- local explanations ----------------
prob = 1 / (1 + np.exp(-lg))
y = te_e[TARGET].values
cases = {}
tp = np.where((y == 1) & (prob >= thr))[0]
fn = np.where((y == 1) & (prob < thr))[0]
tn = np.where((y == 0) & (prob < thr))[0]
cases["A_high_risk_correct"] = int(tp[np.argmax(prob[tp])]) if len(tp) else None
cases["B_missed_default"] = int(fn[np.argmin(np.abs(prob[fn] - 0.25))])
cases["C_borderline"] = int(np.argmin(np.abs(prob - thr)))
cases["D_low_risk_correct"] = int(tn[np.argmin(prob[tn])])


def fmt(f, v):
    if f in ("SEX",):
        return "female" if v == 2 else "male"
    if f.startswith("PAY_") and not f.startswith("PAY_AMT"):
        v = int(v)
        # UCI documents -1 (pay duly) and 1-9 (months of delay; 9 = nine months or more); -2 and 0 are undocumented
        return {-2: "code -2 (undocumented; read as no balance due)", -1: "paid duly",
                0: "code 0 (undocumented; read as revolving)", 9: "9 or more months late"}.get(v, f"{v} month(s) late")
    if f in ("EDUCATION",):
        return {1: "graduate school", 2: "university", 3: "high school", 4: "other"}[int(v)]
    if f == "MARRIAGE":
        return {1: "married", 2: "single", 3: "other"}[int(v)]
    if f == "AGE":
        return f"{int(v)}"
    return f"NT${v:,.0f}"


def text_expl(i, k=3):
    s = SV[i]
    order = np.argsort(-np.abs(s))
    up = [j for j in order if s[j] > 0][:k]
    dn = [j for j in order if s[j] < 0][:2]
    p = prob[i]
    dec = "FLAG for review (predicted default)" if p >= thr else "APPROVE / no flag"
    t = f"Predicted default probability {p:.2%} (threshold {thr:.1%}) -> {dec}. "
    t += "Main factors raising risk: " + "; ".join(f"{LABELS[FEATURES[j]]} = {fmt(FEATURES[j], te_e.iloc[i][FEATURES[j]])} (+{s[j]:.2f})" for j in up) + ". "
    if dn:
        t += "Factors lowering risk: " + "; ".join(f"{LABELS[FEATURES[j]]} = {fmt(FEATURES[j], te_e.iloc[i][FEATURES[j]])} ({s[j]:.2f})" for j in dn) + "."
    return t


local = {}
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for a, (name, i) in zip(axes.ravel(), cases.items()):
    s = SV[i]
    order = np.argsort(-np.abs(s))[:8][::-1]
    a.barh([f"{FEATURES[j]} = {fmt(FEATURES[j], te_e.iloc[i][FEATURES[j]])}" for j in order], s[order],
           color=["#E45756" if s[j] > 0 else "#4C78A8" for j in order])
    a.axvline(0, color="grey", lw=0.7)
    a.set_title(f"Case {name[0]}: true={'default' if y[i] else 'no default'}, p(default)={prob[i]:.2f}", fontsize=10)
    a.set_xlabel(f"SHAP (log-odds); base value {base:.2f}, other {len(FEATURES) - 8} features sum {s.sum() - s[order].sum():+.2f}")
    local[name] = {"row": int(i), "test_row": int(ex_idx[i]), "true": int(y[i]), "prob": float(prob[i]), "text": text_expl(i),
                   "top": [(FEATURES[j], float(te_e.iloc[i][FEATURES[j]]), float(s[j])) for j in np.argsort(-np.abs(s))[:8]]}
plt.suptitle("Local DeepSHAP explanations (red raises default risk, blue lowers it)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "shap_local_cases.png"), dpi=200)
plt.close()

# ---------------- evaluation 1: deletion curve (faithfulness, Lecture 6) ----------------
mu_t = Xtr.mean(0)


# run on flagged clients: delete the most risk-increasing features first
XE_f = np.where(prob >= thr)[0][:300]


def run_del(order_name):
    out = []
    for i in XE_f:
        x = XE[i].copy()
        if order_name == "shap":
            order = np.argsort(-SV[i])
        elif order_name == "abs_shap":
            order = np.argsort(-np.abs(SV[i]))
        else:
            order = rng.permutation(len(FEATURES))
        ps = [prob[i]]
        for f in order:
            x[pre.groups[FEATURES[f]]] = mu_t[pre.groups[FEATURES[f]]]
            ps.append(1 / (1 + np.exp(-logit(model, x[None])[0])))
        out.append(ps)
    return np.array(out)


del_shap = run_del("shap")
del_rand = np.mean([run_del("random") for _ in range(5)], 0)
k = np.arange(len(FEATURES) + 1)
auc = lambda c: float(np.trapezoid(c.mean(0), k) / len(FEATURES))
from scipy.stats import wilcoxon
per_shap = np.trapezoid(del_shap, k, axis=1) / len(FEATURES)
per_rand = np.trapezoid(del_rand, k, axis=1) / len(FEATURES)
w = wilcoxon(per_shap, per_rand, alternative="less")
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(k, del_shap.mean(0), marker="o", ms=3, color="#E45756", label=f"DeepSHAP order (AUC {auc(del_shap):.3f})")
ax.plot(k, del_rand.mean(0), marker="o", ms=3, color="grey", label=f"Random order (AUC {auc(del_rand):.3f})")
ax.axhline(thr, ls="--", color="black", lw=0.8, label=f"decision threshold {thr:.2f}")
ax.set_xlabel("number of features replaced by training mean"); ax.set_ylabel("mean p(default)")
ax.set_title(f"Deletion test on {len(XE_f)} flagged clients (lower = more faithful)", fontsize=10)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "shap_deletion_curve.png"), dpi=200)
plt.close()
flip_k_shap = [int(np.argmax(np.array(c) < thr)) if (np.array(c) < thr).any() else None for c in del_shap]

# ---------------- evaluation 2: XAIB benchmark metrics ----------------
from xaib.base import Dataset as XDataset, Explainer as XExplainer, Model as XModel
from xaib.metrics.feature_importance import (CovariateRegularity, OtherDisagreement, ParameterRandomizationCheck,
                                              SmallNoiseCheck, Sparsity)


class DS(XDataset):
    def __init__(self, X, yv):
        super().__init__(); self.X, self.y = X, yv
    def __getitem__(self, i):
        return {"item": self.X[i], "label": int(self.y[i])}
    def __len__(self):
        return len(self.X)


class M(XModel):
    def __init__(self, net):
        super().__init__(); self.net = net
    def predict(self, x):
        return logit(self.net, np.asarray(x, dtype=np.float32))


class DeepShapX(XExplainer):
    def __init__(self):
        super().__init__(); self.name = "deepshap"
    def predict(self, x, m):
        v, _ = deepshap(m.net, np.asarray(x, dtype=np.float32))
        return to_raw(v)


class KernelShapX(XExplainer):
    def __init__(self):
        super().__init__(); self.name = "kernelshap"
        self.bg = shap.kmeans(Xtr, 20)
    def predict(self, x, m):
        e = shap.KernelExplainer(lambda z: logit(m.net, z.astype(np.float32)), self.bg)
        return to_raw(np.asarray(e.shap_values(np.asarray(x), nsamples=300, silent=True)).reshape(len(x), -1))


class AbsX(XExplainer):
    """|attribution| version, used for the magnitude-based metrics (sparsity, covariate regularity)."""
    def __init__(self, base):
        super().__init__(); self.base = base; self.name = base.name + "_abs"
    def predict(self, x, m):
        return np.abs(self.base.predict(x, m))


class RandomX(XExplainer):
    def __init__(self):
        super().__init__(); self.name = "random"; self.r = np.random.default_rng(0)
    def predict(self, x, m):
        return self.r.normal(size=(len(x), len(FEATURES)))


class ConstantX(XExplainer):
    def __init__(self):
        super().__init__(); self.name = "constant"
    def predict(self, x, m):
        return np.ones((len(x), len(FEATURES)))


n_b = 200
ds = DS(XE[:n_b], y[:n_b])
noise = rng.normal(0, 0.01, size=XE[:n_b].shape).astype(np.float32)
noise[:, [c for c in range(XE.shape[1]) if "=" in pre.cols[c] or pre.cols[c] == "SEX"]] = 0  # keep binary columns binary
noisy_ds = DS(XE[:n_b] + noise, y[:n_b])
rand_net = MLP(XE.shape[1]); torch.manual_seed(123); rand_net.eval()
m, mr = M(model), M(rand_net)
ksx = KernelShapX()
bench = {}
for ex in [DeepShapX(), RandomX(), ConstantX()]:
    r = {"parameter_randomization_check (higher=better)": ParameterRandomizationCheck(ds, m, mr).compute(ex, batch_size=50),
         "small_noise_check (lower=better)": SmallNoiseCheck(ds, noisy_ds, m).compute(ex, batch_size=50),
         "sparsity of |attribution| (higher=better)": Sparsity(ds, m).compute(AbsX(ex), batch_size=50),
         "covariate_regularity of |attribution| (lower=better)": CovariateRegularity(ds, m).compute(AbsX(ex), batch_size=50)}
    bench[ex.name] = {k2: float(v) for k2, v in r.items()}
ds_small = DS(XE[:60], y[:60])
bench["deepshap"]["other_disagreement_vs_kernelshap (lower=better)"] = float(OtherDisagreement(ds_small, m).compute(DeepShapX(), batch_size=60, expls=[ksx]))
bench["random"]["other_disagreement_vs_kernelshap (lower=better)"] = float(OtherDisagreement(ds_small, m).compute(RandomX(), batch_size=60, expls=[ksx]))

# rank agreement with KernelSHAP (model-agnostic) on the same 60 clients
ks_vals = ksx.predict(XE[:60], m)
rho_local = [spearmanr(np.abs(SV[i]), np.abs(ks_vals[i])).statistic for i in range(60)]
rho_global = spearmanr(np.abs(SV[:60]).mean(0), np.abs(ks_vals).mean(0)).statistic
# model randomisation: Spearman of global importance
sv_r, _ = deepshap(rand_net, XE[:n_b])
rho_rand = spearmanr(np.abs(SV[:n_b]).mean(0), np.abs(to_raw(sv_r)).mean(0)).statistic
rho_rand_local = float(np.mean([spearmanr(np.abs(SV[i]), np.abs(to_raw(sv_r)[i])).statistic for i in range(n_b)]))

res = {"base_value_logit": base, "n_explained": N_EXPL, "n_background": len(bg_idx),
       "additivity_max_abs_error": float(add_err.max()), "additivity_mean_abs_error": float(add_err.mean()),
       "global_importance": imp.to_dict(), "mean_signed_shap": imp_signed.to_dict(),
       "sensitive_share_of_total_abs_shap": float(imp[["SEX", "AGE", "MARRIAGE", "EDUCATION"]].sum() / imp.sum()),
       "pay_share_of_total_abs_shap": float(imp[[f for f in FEATURES if f.startswith("PAY_") and "AMT" not in f]].sum() / imp.sum()),
       "deletion": {"n_flagged": int(len(XE_f)), "auc_shap": auc(del_shap), "auc_random": auc(del_rand),
                    "wilcoxon_p_shap_lt_random": float(w.pvalue),
                    "median_features_to_flip": float(np.median([f for f in flip_k_shap if f is not None])),
                    "share_flipped_within_3": float(np.mean([f is not None and f <= 3 for f in flip_k_shap]))},
       "xaib": bench,
       "kernelshap_agreement": {"n": 60, "local_spearman_mean": float(np.nanmean(rho_local)), "global_spearman": float(rho_global)},
       "randomisation": {"global_spearman_trained_vs_random": float(rho_rand), "local_spearman_mean": rho_rand_local},
       "cases": local}
with open(os.path.join(OUT, "shap_results.json"), "w") as f:
    json.dump(res, f, indent=2, default=float)
print(json.dumps({k: v for k, v in res.items() if k not in ("cases", "global_importance", "mean_signed_shap")}, indent=1, default=float))
print(imp.round(4).to_string())
for k2, v in local.items():
    print(k2, v["text"])
