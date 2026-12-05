"""Steps 2 and 3 of the pipeline: pre-processing and segmentation.

Segmentation is colour-space based (HSV), which works well for leaf photos:
  1. leaf mask      - green/yellow-green pixels, closed and hole-filled
  2. lesion mask    - pixels INSIDE the leaf that are not healthy green
                      (pale, brown, yellow or dried tissue)
"""
import cv2
import numpy as np
from config import SEG_SIZE


# ---------------------------------------------------------------- pre-processing
def preprocess(bgr: np.ndarray, size: int = SEG_SIZE) -> np.ndarray:
    """Resize -> edge-preserving denoise -> CLAHE lighting fix -> mild sharpen."""
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    img = cv2.bilateralFilter(img, 5, 40, 40)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    return cv2.addWeighted(img, 1.3, blur, -0.3, 0)


# ---------------------------------------------------------------- helpers
def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _clean_leaf_mask(mask, min_frac=0.02, hole_frac=0.10):
    h, w = mask.shape
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(11))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):                      # drop tiny green specks (weeds, noise)
        if stats[i, cv2.CC_STAT_AREA] >= min_frac * h * w:
            keep[lab == i] = 255
    # fill holes (lesions / pale patches) that are enclosed by leaf tissue
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(keep), connectivity=4)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches_border and area <= hole_frac * h * w:
            keep[lab == i] = 255
    return keep


# ---------------------------------------------------------------- segmentation
def segment(img: np.ndarray) -> dict:
    """Return masks, overlay and simple lesion statistics for a pre-processed BGR image."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]

    # broad "leaf-like" colours (green + yellowish green) -> leaf candidate
    leaf_raw = cv2.inRange(hsv, (20, 40, 35), (95, 255, 255))
    # strict healthy green
    healthy = cv2.inRange(hsv, (33, 40, 35), (95, 255, 255))

    leaf = _clean_leaf_mask(leaf_raw)
    leaf_area = int(np.count_nonzero(leaf))

    # lesions = inside the leaf but not healthy green
    lesion = cv2.bitwise_and(leaf, cv2.bitwise_not(healthy))
    lesion = cv2.morphologyEx(lesion, cv2.MORPH_OPEN, _ellipse(5))     # removes veins / edges
    min_area = max(30, int(0.002 * max(leaf_area, 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lesion, connectivity=8)
    clean = np.zeros_like(lesion)
    areas = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a >= min_area:
            clean[lab == i] = 255
            areas.append(int(a))
    lesion = clean
    lesion_area = int(np.count_nonzero(lesion))

    # visual outputs
    segmented = np.full_like(img, 255)
    segmented[leaf > 0] = img[leaf > 0]
    overlay = img.copy()
    tint = overlay.copy()
    tint[lesion > 0] = (0, 0, 255)
    overlay = cv2.addWeighted(tint, 0.45, overlay, 0.55, 0)
    cnts, _ = cv2.findContours(lesion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 0, 255), 1)
    lc, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, lc, -1, (0, 200, 0), 1)

    return {
        "image": img,
        "leaf_mask": leaf,
        "lesion_mask": lesion,
        "segmented": segmented,
        "overlay": overlay,
        "leaf_area": leaf_area,
        "leaf_area_ratio": leaf_area / float(h * w),
        "lesion_area": lesion_area,
        "severity": 100.0 * lesion_area / leaf_area if leaf_area else 0.0,
        "n_lesions": len(areas),
        "largest_lesion_ratio": (max(areas) / leaf_area) if areas and leaf_area else 0.0,
    }
