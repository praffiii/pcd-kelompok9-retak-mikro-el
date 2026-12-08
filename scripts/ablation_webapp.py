"""Leave-one-out ablation of webapp/solar_defect_pipeline.py on the 901 definitive ELPV mono cells (p=0 vs p=1).

Each scenario switches off one stage; everything else stays at the default parameters.
tau = 0.5% DAR (Grade A boundary) is fixed for every scenario: nothing is tuned on these cells.
ROC-AUC uses DAR% as the score, so it does not depend on tau.

Usage: python scripts/ablation_webapp.py > results/ablation_webapp.txt
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
from solar_defect_pipeline import ClassicalSolarDefectPipeline as Full  # noqa: E402

DATA = ROOT / "data/elpv/src/elpv_dataset/data"
TAU = 0.5


class NoMedian(Full):
    def step1_preprocess_contrast(self, gray):
        return self.clahe.apply(gray)


class NoClahe(Full):
    def step1_preprocess_contrast(self, gray):
        return cv2.medianBlur(gray, 3)


class NoBusbarMask(Full):
    """Border mask kept, busbar lines not masked."""

    def step2_suppress_busbar(self, img_clahe):
        mask, _ = super().step2_suppress_busbar(img_clahe)
        b = self.border
        mask[b:-b, b:-b] = 0
        resp = cv2.morphologyEx(255 - img_clahe, cv2.MORPH_TOPHAT, self.se_disk)
        resp[mask > 0] = 0
        return mask, resp


class NoBorderMask(Full):
    def __init__(self):
        super().__init__(border=0)

    def step2_suppress_busbar(self, img_clahe):
        # border=0 makes mask[:0] / mask[-0:] select the whole image, so the border step is skipped explicitly
        inv = 255 - img_clahe
        row_std, col_std = inv.mean(axis=1).std(), inv.mean(axis=0).std()
        if row_std >= col_std * self.orientation_ratio:
            ses = [self.se_h]
        elif col_std >= row_std * self.orientation_ratio:
            ses = [self.se_v]
        else:
            ses = [self.se_h, self.se_v]
        mask = np.zeros_like(inv)
        for se in ses:
            _, m = cv2.threshold(cv2.morphologyEx(inv, cv2.MORPH_OPEN, se), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mask |= cv2.dilate(m, self.se_dilate)
        resp = cv2.morphologyEx(inv, cv2.MORPH_TOPHAT, self.se_disk)
        resp[mask > 0] = 0
        return mask, resp


class NoTopHat(Full):
    """Otsu straight on the inverted CLAHE image (masks kept)."""

    def step2_suppress_busbar(self, img_clahe):
        mask, _ = super().step2_suppress_busbar(img_clahe)
        resp = 255 - img_clahe
        resp[mask > 0] = 0
        return mask, resp


class NoNoiseFloor(Full):
    def __init__(self):
        super().__init__(noise_floor=0)


class NoCclFilter(Full):
    """Closing kept, every component counted."""

    def __init__(self):
        super().__init__(min_area=0, min_aspect_ratio=0.0)


SCENARIOS = [
    ("Pipeline lengkap", Full()),
    ("Tanpa median 3x3", NoMedian()),
    ("Tanpa CLAHE", NoClahe()),
    ("Tanpa masker busbar", NoBusbarMask()),
    ("Tanpa masker tepi 8 px", NoBorderMask()),
    ("Tanpa Black Top-Hat", NoTopHat()),
    ("Tanpa noise floor 15", NoNoiseFloor()),
    ("Tanpa filter CCL", NoCclFilter()),
]

rows = [line.split() for line in (DATA / "labels.csv").read_text().splitlines()]
cells = [(path, int(float(p))) for path, p, kind in rows if kind == "mono" and float(p) in (0.0, 1.0)]
images = [cv2.imread(str(DATA / path), cv2.IMREAD_GRAYSCALE) for path, _ in cells]
y = np.array([label for _, label in cells])

print(f"ELPV mono definitive N={len(y)} (normal={int((y == 0).sum())}, defective={int((y == 1).sum())}), tau={TAU}% fixed")
print(f"{'scenario':24} {'Acc':>7} {'Spec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'medDAR_normal':>14} {'medDAR_defect':>14}")
for name, pipe in SCENARIOS:
    dar = np.array([pipe.execute_pipeline(img)["metrics"]["dar_percent"] for img in images])
    pred = dar >= TAU
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn)
    print(
        f"{name:24} {(tp + tn) / len(y):7.4f} {tn / (tn + fp):7.4f} {tp / (tp + fn):7.4f} {f1:7.4f} {roc_auc_score(y, dar):7.4f} "
        f"{np.median(dar[y == 0]):14.4f} {np.median(dar[y == 1]):14.4f}"
    )
