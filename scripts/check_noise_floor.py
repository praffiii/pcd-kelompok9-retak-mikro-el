"""Measure the noise floor in Step 3 of webapp/solar_defect_pipeline.py.

Final threshold T = max(T_otsu, 15) on the Black Top-Hat response R; pixels with R >= T become crack candidates.
Reports peak R, T_otsu and final T for reference images, then how often the floor is active on ELPV mono.

Usage: python scripts/check_noise_floor.py > results/noise_floor_check.txt
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "webapp"))
from solar_defect_pipeline import ClassicalSolarDefectPipeline  # noqa: E402

DATA = ROOT / "data/elpv/src/elpv_dataset/data"
pipe = ClassicalSolarDefectPipeline()


def synthetic(delta_i=None):
    """Same construction as the team's test_empirical_challenger.py: vignetted 300x300 cell, two busbars."""
    img = np.full((300, 300), 180, dtype=np.uint8)
    y, x = np.ogrid[:300, :300]
    img = np.clip(img - np.sqrt((x - 150) ** 2 + (y - 150) ** 2) * 0.25, 0, 255).astype(np.uint8)
    img[:, 100:103] = 40
    img[:, 200:203] = 40
    if delta_i is not None:
        crack = np.zeros_like(img)
        cv2.line(crack, (80, 50), (200, 180), 255, 2)
        img[crack > 0] = np.clip(img[crack > 0].astype(int) - delta_i, 0, 255).astype(np.uint8)
    return img


def measure(img):
    gray = pipe._to_grayscale_and_resize(img)
    _, resp = pipe.step2_suppress_busbar(pipe.step1_preprocess_contrast(gray))
    t_otsu, _ = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = pipe.execute_pipeline(img)["metrics"]
    return int(resp.max()), int(t_otsu), int(max(t_otsu, pipe.noise_floor)), m


refs = {
    "synthetic clean (no crack)": synthetic(),
    "synthetic crack dI=8": synthetic(8),
    "cell0004.png (p=0)": cv2.imread(str(DATA / "images/cell0004.png"), cv2.IMREAD_GRAYSCALE),
    "cell0002.png (p=1)": cv2.imread(str(DATA / "images/cell0002.png"), cv2.IMREAD_GRAYSCALE),
    "cell0513.png (p=1)": cv2.imread(str(DATA / "images/cell0513.png"), cv2.IMREAD_GRAYSCALE),
}
print(f"{'image':28} {'peak R':>6} {'T_otsu':>6} {'T':>4}  crack_px  DAR%    grade")
for name, img in refs.items():
    peak, t_otsu, t, m = measure(img)
    print(f"{name:28} {peak:6} {t_otsu:6} {t:4}  {m['defect_pixels']:8}  {m['dar_percent']:6.2f}  {m['status_grade'].split(' (')[0]}")

rows = [line.split() for line in (DATA / "labels.csv").read_text().splitlines()]
mono = [path for path, _, kind in rows if kind == "mono"]
peaks, otsus = [], []
for path in mono:
    peak, t_otsu, _, _ = measure(cv2.imread(str(DATA / path), cv2.IMREAD_GRAYSCALE))
    peaks.append(peak)
    otsus.append(t_otsu)
peaks, otsus = np.array(peaks), np.array(otsus)
print(f"\nELPV mono N={len(mono)}")
print(f"peak R < 15 (empty mask): {int((peaks < 15).sum())}")
print(f"T_otsu < 15, floor raises the threshold: {int(((otsus < 15) & (peaks >= 15)).sum())}")
print(f"T_otsu >= 15, Otsu used as is: {int((otsus >= 15).sum())}")
print(f"T_otsu median={np.median(otsus):.0f}, min={otsus.min()}, max={otsus.max()}")
