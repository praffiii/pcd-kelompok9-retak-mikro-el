"""Compare two input-resize policies for webapp/solar_defect_pipeline.py.

  cap600   : shrink only when the longest side > 600 px (the old report text)
  fixed300 : always rescale the longest side to 300 px (ELPV scale, current pipeline)

Higher-resolution uploads are simulated by upscaling the 901 definitive ELPV mono
cells (p=0 vs p=1) by 2x and 4x with INTER_CUBIC.

Usage: python scripts/eval_resize_policy.py > results/resize_policy_eval.txt
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
from solar_defect_pipeline import ClassicalSolarDefectPipeline  # noqa: E402

DATA = ROOT / "data/elpv/src/elpv_dataset/data"
TAU = 0.5


def resize_longest(img, side):
    h, w = img.shape
    s = side / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


POLICIES = {
    "cap600": lambda img: resize_longest(img, 600) if max(img.shape) > 600 else img,
    "fixed300": lambda img: resize_longest(img, 300),
}

# Feed the pipeline an image already at its working size; bypass its own resize step.
ClassicalSolarDefectPipeline._to_grayscale_and_resize = staticmethod(lambda img: img)
pipe = ClassicalSolarDefectPipeline()

rows = [line.split() for line in (DATA / "labels.csv").read_text().splitlines()]
cells = [(path, int(float(p))) for path, p, kind in rows if kind == "mono" and float(p) in (0.0, 1.0)]
images = [(cv2.imread(str(DATA / path), cv2.IMREAD_GRAYSCALE), y) for path, y in cells]
y = np.array([label for _, label in images])

print(f"ELPV mono definitive cells N={len(y)} (normal={int((y == 0).sum())}, defective={int((y == 1).sum())}), tau={TAU}%")
for name, policy in POLICIES.items():
    for factor in (1, 2, 4):
        dar = []
        for img, _ in images:
            src = img if factor == 1 else cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            dar.append(pipe.execute_pipeline(policy(src))["metrics"]["dar_percent"])
        dar = np.array(dar)
        acc = ((dar >= TAU) == y).mean()
        print(f"{name:8} upload={300 * factor:4}px  Acc={acc:.4f}  AUC={roc_auc_score(y, dar):.4f}")
