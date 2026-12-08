"""Regenerate report Figures 3-5 from webapp/solar_defect_pipeline.py.

Run scripts/report_numbers.py first (it writes results/report_dar_mono.csv).
Usage: python scripts/make_report_figures.py  (7-8 pt text at print size)
         -> results/figures/fig3_stages.png, fig4_confusion_roc.png, fig5_grades.png
"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
from solar_defect_pipeline import ClassicalSolarDefectPipeline  # noqa: E402

DATA = ROOT / "data/elpv/src/elpv_dataset/data"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
TAU = 0.5
pipe = ClassicalSolarDefectPipeline()
rgb = lambda bgr: cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # noqa: E731

# Figures are drawn at their printed size (one IEEE column, 3.43 in) so font sizes are the real point sizes on paper.
COL_IN = 3.43
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "savefig.dpi": 300})


def run(name):
    return pipe.execute_pipeline(cv2.imread(str(DATA / f"images/{name}.png"), cv2.IMREAD_GRAYSCALE))


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


# ---- Figure 3: stages on cell0513 -----------------------------------------------
r = run("cell0513")
tophat = cv2.cvtColor(cv2.convertScaleAbs(r["crack_resp"], alpha=3), cv2.COLOR_GRAY2BGR)
tophat[r["mask_busbar"] > 0] = (120, 70, 45)
panels = [
    ("1. Foto asli", r["img_gray"], "gray"),
    ("2. Median + CLAHE", r["img_clahe"], "gray"),
    ("3. Busbar + Top-Hat", rgb(tophat), None),
    ("4. Biner Otsu", r["raw_binary"], "gray"),
    ("5a. Filter CCL", r["final_mask"], "gray"),
    (f"5b. Hasil ({fmt(r['metrics']['dar_percent'])}%)", rgb(r["overlay"]), None),
]
fig, axes = plt.subplots(2, 3, figsize=(COL_IN, 2.45))
for ax, (title, img, cmap) in zip(axes.flat, panels):
    ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
    ax.set_title(title, pad=2)
    ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=0.05, hspace=0.16)
fig.savefig(OUT / "fig3_stages.png")
plt.close(fig)

# ---- Figure 4: confusion matrix + ROC on definitive cells ------------------------
rows = list(csv.DictReader(open(ROOT / "results/report_dar_mono.csv")))
tegas = [(int(float(r["p"])), float(r["dar_percent"])) for r in rows if float(r["p"]) in (0.0, 1.0)]
y = np.array([a for a, _ in tegas])
s = np.array([b for _, b in tegas])
pred = (s >= TAU).astype(int)
cm = confusion_matrix(y, pred)
acc = (pred == y).mean()
tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
f1 = 2 * tp / (2 * tp + fp + fn)
auc = roc_auc_score(y, s)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_IN, 1.78), gridspec_kw={"width_ratios": [1, 1.25]})
a1.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    a1.text(j, i, str(v), ha="center", va="center", fontsize=9, fontweight="bold", color="white" if v > cm.max() / 2 else "black")
a1.set_xticks([0, 1], ["Pred. A", "Pred. B/C"])
a1.set_yticks([0, 1], ["Normal\n(p=0)", "Cacat\n(p=1)"])
a1.tick_params(length=2, pad=1)
a1.set_title(f"Matriks konfusi (N={len(y)})\nAk. {fmt(acc * 100)}% | F1 {fmt(f1 * 100)}%", pad=3)
fpr, tpr, _ = roc_curve(y, s)
a2.plot(fpr, tpr, color="navy", lw=1.2, label=f"DAR% (AUC {auc:.4f})".replace(".", ","))
a2.plot([0, 1], [0, 1], "--", color="gray", lw=0.8, label="Acak (AUC 0,5)")
a2.set_xlabel("FPR (1 − Spesifisitas)", labelpad=1)
a2.set_ylabel("TPR (Recall)", labelpad=1)
a2.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
a2.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
a2.tick_params(length=2, pad=1)
a2.set_title("Kurva ROC skor DAR%", pad=3)
a2.legend(loc="lower right", fontsize=6.5, handlelength=1.5, borderpad=0.3, labelspacing=0.2)
a2.grid(alpha=0.3, lw=0.4)
fig.subplots_adjust(left=0.13, right=0.98, bottom=0.19, top=0.86, wspace=0.45)
fig.savefig(OUT / "fig4_confusion_roc.png")
plt.close(fig)

# ---- Figure 5: one sample per grade --------------------------------------------
samples = [("cell0004", "Grade A (Normal)"), ("cell0002", "Grade B (Ringan)"), ("cell0513", "Grade C (Berat)")]
fig, axes = plt.subplots(1, 3, figsize=(COL_IN, 1.42))
for ax, (name, label) in zip(axes, samples):
    res = run(name)
    ax.imshow(rgb(res["overlay"]))
    ax.set_title(f"{label}\n{name} ({fmt(res['metrics']['dar_percent'])}%)", pad=2)
    ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.80, wspace=0.05)
fig.savefig(OUT / "fig5_grades.png")
plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("fig*.png")))
