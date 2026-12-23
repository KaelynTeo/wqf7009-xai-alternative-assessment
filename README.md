# WQF7009 Alternative Assessment: explainable credit-default prediction

Teo Chu Hung (25077846) · WQF7009 Explainable Artificial Intelligence · Universiti Malaya · 2026/2027 Semester I

Dataset: UCI "Default of Credit Card Clients" (id 350, CC BY 4.0, https://doi.org/10.24432/C55S3H).
Model: PyTorch multilayer perceptron (deep neural network, 28 → 128 → 64 → 32 → 1).
XAI: DeepSHAP (feature importance) and DiCE (counterfactuals) for Task 3; TCAV and an Explainable Boosting
Machine for Task 4.

## Run (CPU is enough; Python 3.12 or later)

```bash
python -m pip install -r requirements.txt
# put "default of credit card clients.xls" from https://archive.ics.uci.edu/dataset/350 into data/
# (if the file is missing, common.py downloads the data with ucimlrepo)
python train_model.py            # Task 2: model, metrics, fairness, Figure 2.1            (~10 s)
python explain_shap.py           # Task 3: DeepSHAP, deletion test, XAIB metrics            (~30 s)
DICE_METHOD=genetic python explain_dice.py   # Task 3: counterfactuals                      (~30 min)
DICE_METHOD=random  python explain_dice.py   # sensitivity check                            (~3 min)
python tcav_demo.py              # Task 4.1: adapted TCAV (Welch t-test vs random CAVs, Holm-corrected)
python ebm_example.py            # Task 4.2: interpretable complex model (EBM)
python monotonicity_check.py     # Section 3.5: controlled sweep of PAY_0 / PAY_2
python extra_analyses.py         # Table 2.5-2.6, Figure 3.7, SHAP-DiCE agreement             (~1 min)
python make_solution_figure.py   # Figure 1.1 (workflow)
python make_dashboard.py         # Figure 1.2 (analyst dashboard mock-up)
python make_report_figures.py    # Figures 2.2 and 2.3
```

Tested on Linux; macOS works the same way. On Windows, use WSL (Windows Subsystem for Linux) to reproduce the
results exactly: `explain_dice.py` caps each DiCE query at 90 s with the Unix-only `signal.SIGALRM` timer. On native
Windows the script still runs (`$env:DICE_METHOD="genetic"; python explain_dice.py` in PowerShell) but without the
time cap, so slow queries can run longer and the found counterfactuals may differ.

DiCE decision-time assumption: clients are scored during the September billing cycle, so only PAY_0, PAY_AMT1 and
BILL_AMT1 may change; all earlier months are recorded history and immutable.

Expected file check: `default of credit card clients.xls` MD5 = 25a64500f543274fd6c9db905bfeb968, 30,000 rows.
Seed 42 everywhere; small numeric differences across machines or library versions are possible.
xai-benchmark 0.3.0 needs cascade-ml 0.13.1 (newer cascade-ml versions break its imports).

## Outputs (outputs/)

| File | Report items |
|---|---|
| metrics.json, mlp.pt, preprocessor.json | Tables 2.1, 2.6-2.8 (trained model and scaler) |
| extra_results.json | Tables 2.5-2.6 (train/validation/test, sensitivity check), Table 3.6 (comprehensiveness, sufficiency, SHAP-DiCE agreement) |
| shap_results.json, shap_values_test1000.npy | Figures 3.1-3.4, 3.6; Tables 3.4, 3.6 |
| dice_genetic_*.csv/json, dice_random_*.csv/json | Tables 3.5, 3.7, B.3; Figure 3.5 |
| tcav_results.json, ebm_results.json, monotonicity_results.json | Figure 4.1, Tables 4.1, B.2; Figure 4.2; Section 3.5 |
| figures/*.png | All figures in the report |
| *_stdout.txt | Console logs of each run |
