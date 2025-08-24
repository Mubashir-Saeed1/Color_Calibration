# src/train_calibrator.py
# -----------------------
# Learns a mapping from raw camera RGB -> calibrated RGB.
# Expects a CSV at data/calibration_pairs.csv with columns:
# raw_R,raw_G,raw_B,target_R,target_G,target_B  (0–255 integers)
#
# Usage:
#   python src/train_calibrator.py
# Optional:
#   python src/train_calibrator.py --data data/your_file.csv --epochs 300 --quantize float16

import argparse
import os
import sys
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers


def load_pairs(csv_path: str):
    if not os.path.exists(csv_path):
        print(f"❌ CSV not found: {csv_path}")
        sys.exit(1)
    df = pd.read_csv(csv_path)

    required = ["raw_R","raw_G","raw_B","target_R","target_G","target_B"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"❌ Missing columns in CSV: {missing}")
        print(f"   Required header: {','.join(required)}")
        sys.exit(1)

    if len(df) < 50:
        print(f"⚠️  Only {len(df)} rows found. You’ll get better results with 500–1000+ samples.")

    # clip -> normalize to [0,1]
    X = df[["raw_R","raw_G","raw_B"]].to_numpy(dtype=np.float32)
    Y = df[["target_R","target_G","target_B"]].to_numpy(dtype=np.float32)
    X = np.clip(X, 0, 255) / 255.0
    Y = np.clip(Y, 0, 255) / 255.0
    return X, Y

def build_model():
    # Small MLP: fast on-device, good capacity for color mapping
    model = keras.Sequential([
        layers.Input(shape=(3,)),
        layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-6)),
        layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-6)),
        layers.Dense(3, activation="linear"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model

def train_and_export(csv_path: str, outdir: str, epochs: int, quantize: str | None):
    os.makedirs(outdir, exist_ok=True)

    # 1) data
    X, Y = load_pairs(csv_path)
    # simple train/val split
    n = len(X)
    idx = np.random.permutation(n)
    split = int(0.9 * n)
    train_idx, val_idx = idx[:split], idx[split:]
    Xtr, Ytr = X[train_idx], Y[train_idx]
    Xval, Yval = X[val_idx], Y[val_idx]

    # 2) model
    model = build_model()
    es = callbacks.EarlyStopping(patience=20, restore_best_weights=True, monitor="val_loss")
    rlrop = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5, verbose=1)

    print("🚀 training...")
    hist = model.fit(
        Xtr, Ytr,
        validation_data=(Xval, Yval),
        epochs=epochs,
        batch_size=64,
        callbacks=[es, rlrop],
        verbose=1
    )

    # 3) save Keras model
    keras_path = os.path.join(outdir, "color_calibrator.keras")
    model.save(keras_path)
    print(f"💾 Saved Keras model -> {keras_path}")

    # 4) export TFLite (optionally with quantization)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Quantization choices
    if quantize is not None:
        q = quantize.lower()
        if q == "float16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
            print("⚙️  Using float16 quantization (smaller, nearly same accuracy).")
        elif q == "int8":
            # full-int8 needs a calibration dataset; here we use a small sample from Xtr
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            def rep_data():
                for i in range(min(100, len(Xtr))):
                    yield [Xtr[i:i+1].astype(np.float32)]
            converter.representative_dataset = rep_data
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            print("⚙️  Using int8 quantization (fastest, needs calibration).")
        else:
            print(f"⚠️  Unknown --quantize '{quantize}', exporting float32.")
    else:
        print("⚙️  Exporting float32 TFLite (safest to start).")

    try:
        tflite_model = converter.convert()
    except Exception as e:
        # Fallback: legacy converter if MLIR is funky on your setup
        print(f"⚠️  New converter failed: {e}\n   Trying legacy converter...")
        try:
            converter.experimental_new_converter = False
            tflite_model = converter.convert()
        except Exception as e2:
            print(f"❌ TFLite conversion failed again: {e2}")
            sys.exit(1)

    tflite_path = os.path.join(outdir, "color_calibrator.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"💾 Saved TFLite model -> {tflite_path}")

    # quick evaluation metric (mean ΔE-ish on RGB, just MAE in 0–255 space for intuition)
    preds = model.predict(Xval, verbose=0)
    mae_255 = np.mean(np.abs(preds - Yval)) * 255.0
    print(f"📏 Validation MAE (RGB 0–255 scale): ~{mae_255:.2f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/calibration_pairs.csv", help="CSV with raw/target RGB pairs")
    ap.add_argument("--outdir", default="models", help="Output directory")
    ap.add_argument("--epochs", type=int, default=300, help="Training epochs")
    ap.add_argument("--quantize", choices=["float16","int8"], default=None, help="Optional TFLite quantization")
    args = ap.parse_args()
    train_and_export(args.data, args.outdir, args.epochs, args.quantize)

if __name__ == "__main__":
    main()
