"""Dataset listing + a reproducible train/validation split shared by ML and CNN training."""
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from config import DATA_DIR, SEED, TEST_SIZE

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train", "val", "valid", "validation", "test"}


def _class_roots(data_dir: Path):
    """Support both  data/cotton/<class>/img.jpg  and  data/cotton/train/<class>/img.jpg."""
    subdirs = [d for d in data_dir.iterdir() if d.is_dir()]
    if subdirs and all(d.name.lower() in SPLIT_NAMES for d in subdirs):
        return subdirs
    return [data_dir]


def list_dataset(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")
    entries = []
    for root in _class_roots(data_dir):
        for cdir in sorted(d for d in root.iterdir() if d.is_dir()):
            for p in sorted(cdir.rglob("*")):
                if p.suffix.lower() in IMG_EXT:
                    entries.append((str(p), cdir.name))
    if not entries:
        raise FileNotFoundError(f"No class folders with images found in {data_dir}")
    classes = sorted({c for _, c in entries})
    idx = {c: i for i, c in enumerate(classes)}
    paths = [p for p, _ in entries]
    labels = np.array([idx[c] for _, c in entries])
    return paths, labels, classes


def split_dataset(data_dir=DATA_DIR):
    paths, labels, classes = list_dataset(data_dir)
    tr_p, va_p, tr_y, va_y = train_test_split(
        paths, labels, test_size=TEST_SIZE, stratify=labels, random_state=SEED)
    return tr_p, va_p, tr_y, va_y, classes
