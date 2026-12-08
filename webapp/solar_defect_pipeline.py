"""
Classical 5-step EL solar-cell micro-crack pipeline, as described in the final
report (Section 2.3). Kelompok 9 PCD, S1 Informatika UPNVJ 2026.

Step 1  Median 3x3 + CLAHE
Step 2  Busbar mask (auto orientation, line opening, Otsu, dilation, border) + Black Top-Hat
Step 3  Otsu binarization with a noise floor: T = max(T_otsu, 15)
Step 4  Closing 3x3 + CCL shape filter (area, aspect ratio, circularity)
Step 5  DAR% = N_crack / N_active * 100 -> Grade A / B / C
"""

import cv2
import numpy as np

# All pixel parameters (40 px busbar line, 9x9 disk, 8 px border, 15 px area) are
# calibrated at ELPV scale, so every input is rescaled to a 300 px longest side.
# A 600 px cap dropped ROC-AUC from 0.80 to 0.66 for 600-1200 px uploads.
WORK_SIDE = 300
GRADES = (
    (0.5, "Grade A (Normal / Lolos QC)", "Sel surya layak, aman dilaminasi ke modul."),
    (2.5, "Grade B (Cacat Ringan)", "Terdeteksi retak mikro ringan. Perlu observasi berkala."),
    (float("inf"), "Grade C (Cacat Berat / Tolak)", "Retak meluas atau bercabang. Berisiko hotspot, sel ditolak."),
)


class ClassicalSolarDefectPipeline:
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: int = 8,
        busbar_len: int = 40,
        busbar_dilate: int = 5,
        border: int = 8,
        orientation_ratio: float = 1.15,
        crack_disk_radius: int = 4,
        noise_floor: int = 15,
        min_area: int = 15,
        min_aspect_ratio: float = 2.0,
        max_circularity: float = 0.35,
    ):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
        self.se_h = cv2.getStructuringElement(cv2.MORPH_RECT, (busbar_len, 1))
        self.se_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, busbar_len))
        self.se_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (busbar_dilate, busbar_dilate))
        d = 2 * crack_disk_radius + 1
        self.se_disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
        self.se_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.border = border
        self.orientation_ratio = orientation_ratio
        self.noise_floor = noise_floor
        self.min_area = min_area
        self.min_aspect_ratio = min_aspect_ratio
        self.max_circularity = max_circularity

    @staticmethod
    def _to_grayscale_and_resize(img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
            img = cv2.cvtColor(img, code) if img.shape[2] in (3, 4) else img[:, :, 0]
        if img.ndim != 2:
            raise ValueError(f"Format dimensi citra tidak didukung: {img.shape}")
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        h, w = img.shape
        if max(h, w) != WORK_SIDE:
            s = WORK_SIDE / max(h, w)
            interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
        return img

    def step1_preprocess_contrast(self, gray: np.ndarray) -> np.ndarray:
        return self.clahe.apply(cv2.medianBlur(gray, 3))

    def step2_suppress_busbar(self, img_clahe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (mask_busbar, crack_resp). Busbars are dark lines -> bright on the inverted image."""
        inv = 255 - img_clahe
        row_std, col_std = inv.mean(axis=1).std(), inv.mean(axis=0).std()
        if row_std >= col_std * self.orientation_ratio:
            line_ses = [self.se_h]
        elif col_std >= row_std * self.orientation_ratio:
            line_ses = [self.se_v]
        else:
            line_ses = [self.se_h, self.se_v]

        mask = np.zeros_like(inv)
        for se in line_ses:
            resp = cv2.morphologyEx(inv, cv2.MORPH_OPEN, se)
            _, m = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mask |= cv2.dilate(m, self.se_dilate)
        b = self.border
        mask[:b, :] = mask[-b:, :] = mask[:, :b] = mask[:, -b:] = 255

        # White top-hat on the inverted image == Black Top-Hat on the original.
        crack_resp = cv2.morphologyEx(inv, cv2.MORPH_TOPHAT, self.se_disk)
        crack_resp[mask > 0] = 0
        return mask, crack_resp

    def step3_binarize(self, crack_resp: np.ndarray) -> np.ndarray:
        if crack_resp.max() < self.noise_floor:
            return np.zeros_like(crack_resp)
        t_otsu, _ = cv2.threshold(crack_resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return np.where(crack_resp >= max(t_otsu, self.noise_floor), 255, 0).astype(np.uint8)

    def step4_morphology_and_ccl(self, raw_binary: np.ndarray, mask_busbar: np.ndarray) -> tuple[np.ndarray, list]:
        closed = cv2.morphologyEx(raw_binary, cv2.MORPH_CLOSE, self.se_close)
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
        final = np.zeros_like(closed)
        defects = []
        for i in range(1, n):
            area, w, h = stats[i, cv2.CC_STAT_AREA], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if area < self.min_area:
                continue
            comp = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            perimeter = cv2.arcLength(contours[0], closed=True)
            circularity = 4.0 * np.pi * area / perimeter**2 if perimeter > 0 else 1.0
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            if aspect_ratio >= self.min_aspect_ratio or circularity <= self.max_circularity:
                final[comp > 0] = 255
                defects.append(
                    {
                        "area": int(area),
                        "aspect_ratio": round(float(aspect_ratio), 2),
                        "circularity": round(float(circularity), 3),
                        "centroid": (float(centroids[i][0]), float(centroids[i][1])),
                        "bbox": (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]), int(w), int(h)),
                    }
                )
        final[mask_busbar > 0] = 0  # closing may bleed into the mask; never count masked pixels
        return final, defects

    @staticmethod
    def step5_quantification(final_mask: np.ndarray, mask_busbar: np.ndarray) -> dict:
        active = int(np.count_nonzero(mask_busbar == 0))
        crack = int(np.count_nonzero(final_mask))
        dar = 100.0 * crack / active if active else 0.0
        _, grade, advice = next(g for g in GRADES if dar < g[0])
        return {
            "defect_pixels": crack,
            "active_pixels": active,
            "dar_percent": round(dar, 4),
            "status_grade": grade,
            "rekomendasi": advice,
        }

    def execute_pipeline(self, img_input: np.ndarray) -> dict:
        img_gray = self._to_grayscale_and_resize(img_input)
        img_clahe = self.step1_preprocess_contrast(img_gray)
        mask_busbar, crack_resp = self.step2_suppress_busbar(img_clahe)
        raw_binary = self.step3_binarize(crack_resp)
        final_mask, defects = self.step4_morphology_and_ccl(raw_binary, mask_busbar)
        metrics = self.step5_quantification(final_mask, mask_busbar)

        overlay = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        overlay[final_mask > 0] = (0, 0, 255)
        return {
            "img_gray": img_gray,
            "img_clahe": img_clahe,
            "mask_busbar": mask_busbar,
            "crack_resp": crack_resp,
            "raw_binary": raw_binary,
            "final_mask": final_mask,
            "overlay": overlay,
            "defects": defects,
            "metrics": metrics,
        }
