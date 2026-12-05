"""CNN classifier: fine-tuned Xception (transfer learning) as in Islam et al. (2023).

Head = GlobalMaxPool -> BatchNorm -> Dense(256, ReLU) -> Dropout -> Dense(softmax)
Stage 1: train the new head with the base frozen (lr 1e-3)
Stage 2: unfreeze the top of Xception and fine-tune with a very small lr

Usage:  python train_cnn.py [--epochs1 15] [--epochs2 10] [--batch 32]
"""
import argparse, json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from common import split_dataset
from config import CNN_MODEL_PATH, CLASSES_PATH, CNN_SIZE, SEED


def make_ds(paths, labels, n_classes, batch, training):
    def load(p, y):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.image.resize(img, (CNN_SIZE, CNN_SIZE))
        return img, tf.one_hot(y, n_classes)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(n_classes):
    aug = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(20 / 360),             # +-20 degrees
        layers.RandomZoom((-0.2, 0.2)),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomContrast(0.15),
    ], name="augmentation")
    base = tf.keras.applications.Xception(include_top=False, weights="imagenet",
                                          input_shape=(CNN_SIZE, CNN_SIZE, 3))
    base.trainable = False
    inp = layers.Input((CNN_SIZE, CNN_SIZE, 3))              # raw RGB 0..255
    x = aug(inp)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)            # Xception preprocessing
    x = base(x, training=False)
    x = layers.GlobalMaxPooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out), base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs1", type=int, default=15)
    ap.add_argument("--epochs2", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)

    tr_p, va_p, tr_y, va_y, classes = split_dataset()
    n = len(classes)
    print(f"Classes: {classes}  train={len(tr_p)}  val={len(va_p)}")
    train_ds = make_ds(tr_p, tr_y, n, a.batch, True)
    val_ds = make_ds(va_p, va_y, n, a.batch, False)
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(n), y=tr_y)))

    model, base = build_model(n)
    cbs = [callbacks.ModelCheckpoint(str(CNN_MODEL_PATH), monitor="val_accuracy", save_best_only=True),
           callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
           callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]

    model.compile(tf.keras.optimizers.Adam(1e-3), "categorical_crossentropy", ["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=a.epochs1, class_weight=cw, callbacks=cbs)

    base.trainable = True                                    # fine-tune the top blocks only
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(tf.keras.optimizers.Adam(1e-5), "categorical_crossentropy", ["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=a.epochs2, class_weight=cw, callbacks=cbs)

    model = tf.keras.models.load_model(CNN_MODEL_PATH)       # best checkpoint
    probs = model.predict(val_ds)
    pred = probs.argmax(1)
    print(classification_report(va_y, pred, target_names=classes, digits=4))
    print("Confusion matrix:\n", confusion_matrix(va_y, pred))
    CLASSES_PATH.write_text(json.dumps(classes))
    print(f"Saved -> {CNN_MODEL_PATH}")


if __name__ == "__main__":
    main()
