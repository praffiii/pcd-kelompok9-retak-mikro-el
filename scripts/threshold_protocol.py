"""Calibration/test protocol for the DAR% decision threshold tau.

ELPV mono cells are split 50/50, stratified by expert score p (seed 42). tau is chosen on the
calibration half only (max F1 on its definitive cells, p=0 vs p=1) and then applied to the test half.
The fixed project threshold tau=0.5% is evaluated on the same test half for comparison.
Repeated over 20 seeds to show how stable the chosen tau is.

Needs results/report_dar_mono.csv from scripts/report_numbers.py.
Usage: python scripts/threshold_protocol.py > results/threshold_protocol.txt
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "results/report_dar_mono.csv")))
p = np.array([round(float(r["p"]), 2) for r in rows])
dar = np.array([float(r["dar_percent"]) for r in rows])
idx = np.arange(len(rows))


def metrics(y, score, tau):
    pred = score >= tau
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    return {
        "N": len(y), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Acc": (tp + tn) / len(y), "Spec": tn / (tn + fp), "Prec": tp / max(tp + fp, 1),
        "Rec": tp / (tp + fn), "F1": 2 * tp / (2 * tp + fp + fn), "AUC": roc_auc_score(y, score),
    }


def definitive(sub):
    sub = sub[np.isin(p[sub], (0.0, 1.0))]
    return (p[sub] == 1.0).astype(int), dar[sub]


def best_tau(y, score):
    cands = np.unique(score)
    f1 = [metrics(y, score, t)["F1"] for t in cands]
    return float(cands[int(np.argmax(f1))])


def fmt(m):
    return " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items())


cal, test = train_test_split(idx, test_size=0.5, stratify=p, random_state=42)
y_cal, s_cal = definitive(cal)
y_test, s_test = definitive(test)
tau = best_tau(y_cal, s_cal)
print(f"Split seed 42: calibration {len(cal)} cells ({len(y_cal)} definitive), test {len(test)} cells ({len(y_test)} definitive)")
print(f"tau chosen on calibration (max F1): {tau:.4f}%")
print(f"[calibration, tau_cal] {fmt(metrics(y_cal, s_cal, tau))}")
print(f"[test, tau_cal]        {fmt(metrics(y_test, s_test, tau))}")
print(f"[test, tau=0.5 fixed]  {fmt(metrics(y_test, s_test, 0.5))}")

taus, f1_cal, f1_fix, auc_test = [], [], [], []
for seed in range(20):
    c, t = train_test_split(idx, test_size=0.5, stratify=p, random_state=seed)
    tc = best_tau(*definitive(c))
    yt, st = definitive(t)
    taus.append(tc)
    f1_cal.append(metrics(yt, st, tc)["F1"])
    f1_fix.append(metrics(yt, st, 0.5)["F1"])
    auc_test.append(roc_auc_score(yt, st))
print(f"\n20 seeds: tau_cal median={np.median(taus):.4f}% range={min(taus):.4f}-{max(taus):.4f}%")
print(f"test F1 with tau_cal: mean={np.mean(f1_cal):.4f} sd={np.std(f1_cal):.4f}")
print(f"test F1 with tau=0.5: mean={np.mean(f1_fix):.4f} sd={np.std(f1_fix):.4f}")
print(f"test-half AUC: mean={np.mean(auc_test):.4f} sd={np.std(auc_test):.4f} range={min(auc_test):.4f}-{max(auc_test):.4f}")
