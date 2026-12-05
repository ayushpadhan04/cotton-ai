"""Step 4: feature extraction (colour + texture + lesion shape) from the segmented leaf."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def color_features(img, leaf, lesion):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    m = leaf > 0
    if m.sum() < 50:                      # nothing segmented -> use whole image
        m = np.ones_like(m, dtype=bool)
    f = {}
    for tag, arr, chans in (("hsv", hsv, "HSV"), ("lab", lab, "LAB")):
        for i, c in enumerate(chans):
            v = arr[..., i][m].astype(np.float64)
            f[f"color_{tag}_{c}_mean"] = v.mean()
            f[f"color_{tag}_{c}_std"] = v.std()
    hist, _ = np.histogram(hsv[..., 0][m], bins=8, range=(0, 180))
    for i, v in enumerate(hist / max(hist.sum(), 1)):
        f[f"color_hue_hist_{i}"] = v
    b, g, r = [img[..., i][m].astype(np.float64) for i in range(3)]
    s = r + g + b + 1e-6
    f["color_excess_green"] = np.mean(2 * g / s - r / s - b / s)
    les = lesion > 0
    for i, c in enumerate("HSV"):         # average colour of the diseased area
        f[f"color_lesion_{c}_mean"] = hsv[..., i][les].mean() if les.any() else 0.0
    return f


def texture_features(img, leaf):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(leaf > 0)
    if len(ys) < 50:
        crop, mcrop = gray, np.ones_like(gray, dtype=bool)
    else:
        sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        crop, mcrop = gray[sl], leaf[sl] > 0

    # GLCM on 32 grey levels; level 0 is reserved for background and ignored
    q = np.maximum((crop // 8).astype(np.uint8), 1)
    q[~mcrop] = 0
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=False).astype(np.float64)
    glcm[0, :, :, :] = 0
    glcm[:, 0, :, :] = 0
    tot = glcm.sum(axis=(0, 1), keepdims=True)
    tot[tot == 0] = 1
    glcm /= tot
    f = {}
    for p in GLCM_PROPS:
        vals = graycoprops(glcm, p)                    # shape (distances, angles)
        for di, d in enumerate((1, 3)):
            f[f"texture_glcm_{p}_d{d}"] = float(vals[di].mean())

    lbp = local_binary_pattern(crop, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp[mcrop], bins=10, range=(0, 10))
    for i, v in enumerate(hist / max(hist.sum(), 1)):
        f[f"texture_lbp_{i}"] = float(v)

    edges = cv2.Canny(crop, 60, 150)
    f["texture_edge_density"] = float((edges[mcrop] > 0).mean()) if mcrop.any() else 0.0
    return f


def lesion_features(seg):
    return {
        "lesion_severity_pct": seg["severity"],
        "lesion_count": min(seg["n_lesions"], 50),
        "lesion_largest_ratio": seg["largest_lesion_ratio"],
        "leaf_area_ratio": seg["leaf_area_ratio"],
    }


def extract_features(seg: dict):
    """seg = output of segmentation.segment(). Returns (vector, names)."""
    f = {}
    f.update(color_features(seg["image"], seg["leaf_mask"], seg["lesion_mask"]))
    f.update(texture_features(seg["image"], seg["leaf_mask"]))
    f.update(lesion_features(seg))
    names = list(f.keys())
    return np.array([f[n] for n in names], dtype=np.float32), names


def features_from_path(path):
    """Helper used by training scripts (runs the full classical pipeline on one file)."""
    from segmentation import preprocess, segment
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    vec, _ = extract_features(segment(preprocess(bgr)))
    return vec
