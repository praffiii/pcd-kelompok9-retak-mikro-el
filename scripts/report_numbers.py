"""Every result number quoted in the report, from webapp/solar_defect_pipeline.py on real ELPV data.

Usage: python scripts/report_numbers.py > results/report_numbers.txt
Also writes the per-cell DAR scores to results/report_dar_mono.csv (used by make_report_figures.py).
"""
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
from solar_defect_pipeline import ClassicalSolarDefectPipeline  # noqa: E402

DATA = ROOT / "data/elpv/src/elpv_dataset/data"
TAU = 0.5
pipe = ClassicalSolarDefectPipeline()


def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return platform.processor()


# ---- 1. Whole mono subset ---------------------------------------------------
rows = [line.split() for line in (DATA / "labels.csv").read_text().splitlines()]
mono = [(path, float(p)) for path, p, kind in rows if kind == "mono"]
images = {path: cv2.imread(str(DATA / path), cv2.IMREAD_GRAYSCALE) for path, _ in mono}

for img in list(images.values())[:20]:  # warm-up
    pipe.execute_pipeline(img)
dar, grades, core_ms = {}, Counter(), []
for path, _ in mono:
    t0 = time.perf_counter()
    m = pipe.execute_pipeline(images[path])["metrics"]
    core_ms.append((time.perf_counter() - t0) * 1000)
    dar[path] = m["dar_percent"]
    grades[m["status_grade"].split(" (")[0]] += 1

t0 = time.perf_counter()
for path, _ in mono:
    pipe.execute_pipeline(cv2.imread(str(DATA / path), cv2.IMREAD_GRAYSCALE))
total_ms = (time.perf_counter() - t0) * 1000 / len(mono)

print(f"Device: {cpu_name()} | {platform.platform()} | Python {platform.python_version()} | OpenCV {cv2.__version__}")
print(f"ELPV mono N={len(mono)} | Grades: {dict(sorted(grades.items()))}")
print(f"Time core pipeline (image in memory): mean={np.mean(core_ms):.2f} ms, median={np.median(core_ms):.2f} ms")
print(f"Time incl. file read: mean={total_ms:.2f} ms/img ({1000 / total_ms:.0f} img/s)")

with open(ROOT / "results/report_dar_mono.csv", "w") as f:
    f.write("path,p,dar_percent\n")
    for path, p in mono:
        f.write(f"{path},{p},{dar[path]}\n")

for label, keep in (("tegas p=0 vs p=1", lambda p: p in (0.0, 1.0)), ("p=0 vs p>=2/3", lambda p: p == 0.0 or p > 0.5)):
    sub = [(int(p > 0.5), dar[path]) for path, p in mono if keep(p)]
    y = np.array([a for a, _ in sub])
    s = np.array([b for _, b in sub])
    pred = s >= TAU
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    print(
        f"[{label}] N={len(y)} TN={tn} FP={fp} FN={fn} TP={tp} | Acc={(tp + tn) / len(y):.4f} Spec={tn / (tn + fp):.4f} "
        f"Prec={prec:.4f} Rec={rec:.4f} F1={2 * prec * rec / (prec + rec):.4f} AUC={roc_auc_score(y, s):.4f}"
    )
by_p = {p: Counter() for p in (0.0, 1 / 3, 2 / 3, 1.0)}
for path, p in mono:
    by_p[min(by_p, key=lambda k: abs(k - p))]["A" if dar[path] < TAU else "non-A"] += 1
print("Grade A vs non-A per expert score:", {f"{k:.2f}": dict(v) for k, v in by_p.items()})

# ---- 2. Worked examples --------------------------------------------------------
print()
for name in ("cell0004", "cell0002", "cell0513"):
    res = pipe.execute_pipeline(images[f"images/{name}.png"])
    m = res["metrics"]
    closed = cv2.morphologyEx(res["raw_binary"], cv2.MORPH_CLOSE, pipe.se_close)
    print(
        f"{name}: N_retak={m['defect_pixels']} N_aktif={m['active_pixels']} DAR={m['dar_percent']:.2f}% "
        f"{m['status_grade'].split(' (')[0]} | segments kept={len(res['defects'])} | candidate px before CCL={int((closed > 0).sum())}"
    )


# ---- 3. Controlled synthetic tests (Table 4) -------------------------------------
def synthetic():
    img = np.full((300, 300), 180, dtype=np.uint8)
    y, x = np.ogrid[:300, :300]
    img = np.clip(img - np.sqrt((x - 150) ** 2 + (y - 150) ** 2) * 0.25, 0, 255).astype(np.uint8)
    img[:, 100:103] = 40
    img[:, 200:203] = 40
    return img


def iou(pred, gt):
    p, g = pred > 0, gt > 0
    inter = (p & g).sum()
    prec, rec = inter / max(p.sum(), 1), inter / max(g.sum(), 1)
    return inter / max((p | g).sum(), 1), 2 * prec * rec / max(prec + rec, 1e-9)


print()
img, gt = synthetic(), np.zeros((300, 300), np.uint8)
cv2.line(img, (80, 50), (200, 180), 35, 2)
cv2.line(gt, (80, 50), (200, 180), 255, 2)
res = pipe.execute_pipeline(img)
i, f1 = iou(res["final_mask"], gt)
print(f"[T4 synthetic crack] IoU={i:.4f} F1={f1:.4f} DAR={res['metrics']['dar_percent']:.4f}% {res['metrics']['status_grade'].split(' (')[0]}")

res = pipe.execute_pipeline(synthetic())
print(f"[T4 clean cell] crack px={res['metrics']['defect_pixels']} DAR={res['metrics']['dar_percent']:.4f}% {res['metrics']['status_grade'].split(' (')[0]}")

img, gt = synthetic(), np.zeros((300, 300), np.uint8)
cv2.line(gt, (80, 50), (200, 180), 255, 2)
img[gt > 0] = np.clip(img[gt > 0].astype(int) - 8, 0, 255).astype(np.uint8)
res = pipe.execute_pipeline(img)
i, f1 = iou(res["final_mask"], gt)
print(f"[T4 faint crack dI=8] IoU={i:.4f} F1={f1:.4f} DAR={res['metrics']['dar_percent']:.4f}%")

img, gt = synthetic(), np.zeros((300, 300), np.uint8)
cv2.line(img, (40, 150), (260, 150), 35, 2)
cv2.line(gt, (40, 150), (260, 150), 255, 2)
res = pipe.execute_pipeline(img)
gt_active = gt.copy()
gt_active[res["mask_busbar"] > 0] = 0
i_all, _ = iou(res["final_mask"], gt)
i_act, _ = iou(res["final_mask"], gt_active)
print(f"[T4 crack crossing 2 busbars] IoU full GT={i_all:.4f} | IoU active-zone GT={i_act:.4f}")
