"""Full inference pipeline:  input -> preprocessing -> segmentation -> feature extraction
-> classification (colour/texture ML + CNN, combined) -> output."""
import json
import cv2
import numpy as np
from joblib import load

from config import ML_MODEL_PATH, CNN_MODEL_PATH, CLASSES_PATH, CNN_SIZE
from features import extract_features
from segmentation import preprocess, segment


class CottonPipeline:
    def __init__(self):
        self.ml = None
        self.cnn = None
        self.classes = None
        self.cnn_error = None

        if ML_MODEL_PATH.exists():
            bundle = load(ML_MODEL_PATH)
            self.ml, self.classes = bundle["model"], bundle["classes"]

        if CNN_MODEL_PATH.exists():
            try:
                import tensorflow as tf
                self.cnn = tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)
                cnn_classes = json.loads(CLASSES_PATH.read_text()) if CLASSES_PATH.exists() else None
                if self.classes and cnn_classes and cnn_classes != self.classes:
                    raise ValueError("ML and CNN were trained on different class lists - retrain both.")
                self.classes = self.classes or cnn_classes
            except Exception as e:                       # keep the app usable without TensorFlow
                self.cnn, self.cnn_error = None, str(e)

    @property
    def ready(self):
        return self.classes is not None and (self.ml is not None or self.cnn is not None)

    def analyze(self, bgr, use_cnn=True, use_ml=True, cnn_weight=0.6):
        # 2. pre-processing   3. segmentation
        seg = segment(preprocess(bgr))
        # 4. feature extraction
        vec, names = extract_features(seg)
        result = {"seg": seg, "features": dict(zip(names, vec.tolist())),
                  "probs": {}, "label": None, "confidence": None, "probs_final": None,
                  "no_leaf": seg["leaf_area_ratio"] < 0.05}

        # 5. classification
        if use_ml and self.ml is not None:
            result["probs"]["Colour + texture ML"] = self.ml.predict_proba(vec[None])[0]
        if use_cnn and self.cnn is not None:
            rgb = cv2.cvtColor(cv2.resize(bgr, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB).astype("float32")
            result["probs"]["CNN (Xception)"] = self.cnn.predict(rgb[None], verbose=0)[0]

        p = result["probs"]
        if len(p) == 2:
            final = cnn_weight * p["CNN (Xception)"] + (1 - cnn_weight) * p["Colour + texture ML"]
        elif len(p) == 1:
            final = next(iter(p.values()))
        else:
            return result
        i = int(np.argmax(final))
        result.update(label=self.classes[i], confidence=float(final[i]), probs_final=final)
        return result
