"""Shared data loading, preprocessing and model definition.

Dataset: UCI "Default of Credit Card Clients" (Yeh & Lien, 2009), id 350.
Target: default payment next month (1 = default, 0 = no default) -> binary classification.
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_XLS = os.path.join(ROOT, "data", "default of credit card clients.xls")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
SEED = 42
TARGET = "default"

FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
            "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
            "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
            "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
MONEY = ["LIMIT_BAL"] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
CATEG = {"EDUCATION": [1, 2, 3, 4], "MARRIAGE": [1, 2, 3]}
SENSITIVE = ["SEX", "AGE", "MARRIAGE", "EDUCATION"]

LABELS = {
    "LIMIT_BAL": "Credit limit (NT$)", "SEX": "Sex (1=male, 2=female)",
    "EDUCATION": "Education (1=grad, 2=univ, 3=high sch, 4=other)",
    "MARRIAGE": "Marital status (1=married, 2=single, 3=other)", "AGE": "Age (years)",
    "PAY_0": "Repayment status Sep", "PAY_2": "Repayment status Aug", "PAY_3": "Repayment status Jul",
    "PAY_4": "Repayment status Jun", "PAY_5": "Repayment status May", "PAY_6": "Repayment status Apr",
    "BILL_AMT1": "Bill amount Sep", "BILL_AMT2": "Bill amount Aug", "BILL_AMT3": "Bill amount Jul",
    "BILL_AMT4": "Bill amount Jun", "BILL_AMT5": "Bill amount May", "BILL_AMT6": "Bill amount Apr",
    "PAY_AMT1": "Amount paid Sep", "PAY_AMT2": "Amount paid Aug", "PAY_AMT3": "Amount paid Jul",
    "PAY_AMT4": "Amount paid Jun", "PAY_AMT5": "Amount paid May", "PAY_AMT6": "Amount paid Apr",
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_raw():
    """Read the UCI file; fall back to the ucimlrepo API if the file is not present."""
    if os.path.exists(DATA_XLS):
        df = pd.read_excel(DATA_XLS, header=1)
        df = df.rename(columns={"default payment next month": TARGET}).drop(columns=["ID"])
    else:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=350)
        X = ds.data.features.copy()
        X.columns = FEATURES  # X1..X23 in UCI order
        df = X.assign(**{TARGET: ds.data.targets.iloc[:, 0].values})
    return df


def clean(df):
    """Documented cleaning: merge undocumented codes into 'other'."""
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df[FEATURES + [TARGET]].astype(float)


def split(df, seed=SEED):
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(df, test_size=0.15, stratify=df[TARGET], random_state=seed)
    tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=tr[TARGET], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


class Preprocessor:
    """Raw 23 features -> model inputs.

    Money columns: signed log1p then standardise; PAY_*/AGE/LIMIT standardised;
    SEX -> 0/1; EDUCATION and MARRIAGE one-hot. `groups` maps each raw feature to
    its input columns so attributions can be summed back to raw features.
    """

    def fit(self, X):
        Z = self._base(X)
        self.mu = Z.mean(0)
        self.sd = Z.std(0).replace(0, 1)
        self.cols = list(Z.columns)
        self.groups = {f: [i for i, c in enumerate(self.cols) if c == f or c.startswith(f + "=")] for f in FEATURES}
        return self

    def _base(self, X):
        Z = pd.DataFrame(index=X.index)
        for f in FEATURES:
            if f in MONEY:
                Z[f] = np.sign(X[f]) * np.log1p(np.abs(X[f]))
            elif f == "SEX":
                Z[f] = (X[f] == 2).astype(float)
            elif f in CATEG:
                for v in CATEG[f]:
                    Z[f"{f}={v}"] = (X[f] == v).astype(float)
            else:
                Z[f] = X[f]
        return Z

    def transform(self, X):
        Z = self._base(X)[self.cols]
        cont = [c for c in self.cols if "=" not in c and c != "SEX"]
        Z[cont] = (Z[cont] - self.mu[cont]) / self.sd[cont]
        return Z.values.astype(np.float32)

    def state(self):
        return {"mu": self.mu.to_dict(), "sd": self.sd.to_dict(), "cols": self.cols}

    @classmethod
    def from_state(cls, s):
        p = cls()
        p.mu, p.sd, p.cols = pd.Series(s["mu"]), pd.Series(s["sd"]), s["cols"]
        p.groups = {f: [i for i, c in enumerate(p.cols) if c == f or c.startswith(f + "=")] for f in FEATURES}
        return p


class MLP(nn.Module):
    """Feed-forward deep neural network (3 hidden layers), outputs the default logit."""

    def __init__(self, d_in, hidden=(128, 64, 32), p_drop=0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p_drop)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        return self.head(self.body(x))

    def hidden(self, x, layer=2):
        """Activations after the ReLU of hidden layer `layer` (1-based)."""
        h = x
        for i, m in enumerate(self.body):
            h = m(h)
            if isinstance(m, nn.ReLU) and (i // 3) + 1 == layer:
                return h
        raise ValueError(layer)


def load_artifacts():
    """Return (train, val, test, preprocessor, model, threshold)."""
    df = clean(load_raw())
    tr, va, te = split(df)
    with open(os.path.join(OUT, "preprocessor.json")) as f:
        pre = Preprocessor.from_state(json.load(f))
    ck = torch.load(os.path.join(OUT, "mlp.pt"), map_location="cpu", weights_only=False)
    model = MLP(len(pre.cols))
    model.load_state_dict(ck["state"])
    model.eval()
    return tr, va, te, pre, model, ck["threshold"]


class ProbaWrapper:
    """sklearn-style wrapper on raw features (used by DiCE and KernelSHAP)."""

    def __init__(self, pre, model):
        self.pre, self.model = pre, model

    def predict_proba(self, X):
        X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X[FEATURES]
        with torch.no_grad():
            p = torch.sigmoid(self.model(torch.tensor(self.pre.transform(X.astype(float))))).numpy().ravel()
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
