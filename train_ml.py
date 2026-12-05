"""Colour + texture machine-learning classifier (classical pipeline).

Usage:  python train_ml.py
"""
import json
import numpy as np
from joblib import Parallel, delayed, dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import split_dataset
from config import ML_MODEL_PATH, MODEL_DIR, CLASSES_PATH, SEED
from features import features_from_path
from segmentation import preprocess, segment
from features import extract_features
import cv2


def extract_all(paths):
    out = Parallel(n_jobs=-1, verbose=1)(delayed(features_from_path)(p) for p in paths)
    ok = [i for i, v in enumerate(out) if v is not None]
    return np.stack([out[i] for i in ok]), ok


def main():
    tr_p, va_p, tr_y, va_y, classes = split_dataset()
    print(f"Classes: {classes}\nTrain: {len(tr_p)}  Validation: {len(va_p)}")
    Xtr, ok = extract_all(tr_p); ytr = tr_y[ok]
    Xva, ok = extract_all(va_p); yva = va_y[ok]
    _, names = extract_features(segment(preprocess(cv2.imread(tr_p[0]))))

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "svm_rbf": make_pipeline(
            StandardScaler(), SVC(C=10, gamma="scale", probability=True,
                                  class_weight="balanced", random_state=SEED)),
    }
    best_name, best_model, best_f1 = None, None, -1
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        f1 = f1_score(yva, model.predict(Xva), average="macro")
        print(f"{name:14s} macro-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    pred = best_model.predict(Xva)
    print(f"\nBest model: {best_name}\n")
    print(classification_report(yva, pred, target_names=classes, digits=4))
    print("Confusion matrix:\n", confusion_matrix(yva, pred))

    if best_name == "random_forest":
        imp = sorted(zip(names, best_model.feature_importances_), key=lambda t: -t[1])[:10]
        print("\nTop features:", *[f"\n  {n}: {v:.3f}" for n, v in imp])

    dump({"model": best_model, "names": names, "classes": classes}, ML_MODEL_PATH)
    CLASSES_PATH.write_text(json.dumps(classes))
    (MODEL_DIR / "ml_metrics.json").write_text(json.dumps(
        {"model": best_name, "macro_f1": best_f1, "accuracy": float((pred == yva).mean())}, indent=2))
    print(f"\nSaved -> {ML_MODEL_PATH}")


if __name__ == "__main__":
    main()
