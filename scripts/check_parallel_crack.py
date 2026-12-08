"""How well does webapp/solar_defect_pipeline.py find cracks at different angles to the busbars?

Straight 2 px cracks (darkened by DELTA grey levels) are drawn on a real normal ELPV cell whose busbars
are horizontal. Angle 0 deg = parallel to the busbars. Recall = detected crack pixels / crack pixels that lie
in the active zone (outside the busbar and border mask); masked = share of all crack pixels swallowed by the mask. Sanity check only: synthetic cracks, one host cell.

Usage: python scripts/check_parallel_crack.py > results/parallel_crack_check.txt
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
from solar_defect_pipeline import ClassicalSolarDefectPipeline  # noqa: E402

DATA = ROOT / "data/elpv/src/elpv_dataset/data"
DELTA = 40
pipe = ClassicalSolarDefectPipeline()
host = cv2.imread(str(DATA / "images/cell0004.png"), cv2.IMREAD_GRAYSCALE)
base = pipe.execute_pipeline(host)
assert base["metrics"]["defect_pixels"] == 0

# centre of the tallest gap between horizontal busbars (middle column of the busbar mask)
col = base["mask_busbar"][:, 150] > 0
gaps, start = [], None
for r, m in enumerate(col):
    if not m and start is None:
        start = r
    if m and start is not None:
        gaps.append((r - start, start, r))
        start = None
_, g0, g1 = max(gaps)
cy, cx = (g0 + g1) // 2, 150
print(f"Host cell0004.png (p=0, busbars horizontal), crack centre=({cx},{cy}), gap rows {g0}-{g1}, darkening={DELTA}")
print(f"{'angle':>5} {'length':>6}  masked  recall_active  detected/all_crack_px")

for length in (60, 120):
    for angle in (0, 5, 10, 15, 30, 45, 90):
        dx, dy = length / 2 * math.cos(math.radians(angle)), length / 2 * math.sin(math.radians(angle))
        gt = np.zeros_like(host)
        cv2.line(gt, (round(cx - dx), round(cy + dy)), (round(cx + dx), round(cy - dy)), 255, 2)
        img = host.copy()
        img[gt > 0] = np.clip(img[gt > 0].astype(int) - DELTA, 0, 255).astype(np.uint8)
        res = pipe.execute_pipeline(img)
        active_gt = (gt > 0) & (res["mask_busbar"] == 0)
        hit = int((active_gt & (res["final_mask"] > 0)).sum())
        all_px = int((gt > 0).sum())
        masked = 1 - active_gt.sum() / all_px
        recall = f"{hit / active_gt.sum():.2%}" if active_gt.any() else "n/a"
        print(f"{angle:5} {length:6}  {masked:6.1%}  {recall:>13}  {hit}/{all_px}")
