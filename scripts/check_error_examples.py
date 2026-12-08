"""Why the error examples on the slides were misclassified, step by step.

FP: label p = 0 but Grade B/C. FN: label p = 1 but Grade A.
For each cell: peak Black Top-Hat response, Otsu threshold, candidate pixels after step 3,
candidate component areas after closing, and the (aspect ratio, circularity) of every
component the CCL shape filter kept.
Usage: python scripts/check_error_examples.py > results/error_examples.txt
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
from solar_defect_pipeline import ClassicalSolarDefectPipeline  # noqa: E402

DATA = ROOT / "data/elpv/src/elpv_dataset/data/images"
CELLS = (("cell1126", "FP"), ("cell2404", "FP"), ("cell0023", "FN"), ("cell0478", "FN"))

pipe = ClassicalSolarDefectPipeline()
print(f"noise floor {pipe.noise_floor}, min area {pipe.min_area}, AR >= {pipe.min_aspect_ratio} or C <= {pipe.max_circularity}")
for cell, kind in CELLS:
    r = pipe.execute_pipeline(cv2.imread(str(DATA / f"{cell}.png"), cv2.IMREAD_GRAYSCALE))
    resp = r["crack_resp"]
    t_otsu, _ = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(r["raw_binary"], cv2.MORPH_CLOSE, pipe.se_close)
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    areas = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)
    big = [a for a in areas if a >= pipe.min_area]
    kept = [(d["aspect_ratio"], d["circularity"]) for d in r["defects"]]
    m = r["metrics"]
    print(
        f"{cell} {kind} | DAR {m['dar_percent']:.2f}% {m['status_grade'][:7]} | peak {int(resp.max())} | "
        f"Otsu {int(t_otsu)} | candidate px {int(np.count_nonzero(r['raw_binary']))} | "
        f"components >= {pipe.min_area} px: {len(big)} {big[:6]} | kept {len(kept)} "
        f"| kept AR range {min((a for a, _ in kept), default=0):.2f}-{max((a for a, _ in kept), default=0):.2f}"
    )
