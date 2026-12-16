"""Train the on-camera person classifier and export it for the ESP32 firmware.

    python detector/esp/train_esp.py                      # crops from make_crops.py
    python detector/esp/train_esp.py --epochs 2 --no-pretrained   # quick check

Model: MobileNetV1 width 0.25 on 96x96x1, same layout as the original Visual Wake Words model, built only from
ops the firmware registers (Conv2D, DepthwiseConv2D, AveragePool2D, Reshape, Softmax). Output index 0 = not person,
index 1 = person. Int8 in/out; input scale 1/127.5, zero point -1, so the firmware's (grey - 128) feeds it unchanged.

Writes detector/results/esp_person/{model.tflite, person_detect_model_data.cpp, metrics.json, model.keras}.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from esp_common import (ARENA_BYTES, FIRMWARE_OPS, MODEL_SIZE, arena_estimate, input_quant, load_crops,
                        load_interpreter, op_names, person_probs, threshold_metrics, to_float_input, write_c_array)

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.25
# (pointwise filters at width 1.0, depthwise stride) for the 13 MobileNetV1 blocks
BLOCKS = [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2),
          (512, 1), (512, 1), (512, 1), (512, 1), (512, 1), (1024, 2), (1024, 1)]


def build_model(keras):
    L = keras.layers
    x = inp = keras.Input((MODEL_SIZE, MODEL_SIZE, 1), name="image")
    x = L.Conv2D(int(32 * ALPHA), 3, strides=2, padding="same", use_bias=False, name="conv1")(x)
    x = L.BatchNormalization(name="conv1_bn")(x)
    x = L.ReLU(6.0, name="conv1_relu")(x)
    for i, (filters, stride) in enumerate(BLOCKS, 1):
        x = L.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False, name=f"conv_dw_{i}")(x)
        x = L.BatchNormalization(name=f"conv_dw_{i}_bn")(x)
        x = L.ReLU(6.0, name=f"conv_dw_{i}_relu")(x)
        x = L.Conv2D(int(filters * ALPHA), 1, padding="same", use_bias=False, name=f"conv_pw_{i}")(x)
        x = L.BatchNormalization(name=f"conv_pw_{i}_bn")(x)
        x = L.ReLU(6.0, name=f"conv_pw_{i}_relu")(x)
    x = L.AveragePooling2D(pool_size=x.shape[1:3], name="pool")(x)  # AVERAGE_POOL_2D, not MEAN
    x = L.Dropout(0.2)(x)
    x = L.Conv2D(2, 1, padding="same", name="logits")(x)  # 1x1 conv instead of Dense: no FULLY_CONNECTED op
    x = L.Reshape((2,))(x)
    out = L.Softmax(name="prob")(x)
    return keras.Model(inp, out)


def load_imagenet_weights(keras, model):
    """Copy ImageNet MobileNet 0.25 weights; the first conv's RGB kernels are summed into one grey channel."""
    ref = keras.applications.MobileNet(input_shape=(128, 128, 3), alpha=ALPHA, include_top=False, weights="imagenet")
    for layer in model.layers:
        try:
            src = ref.get_layer(layer.name)
        except ValueError:
            continue
        w = src.get_weights()
        if layer.name == "conv1":
            w = [w[0].sum(axis=2, keepdims=True)]
        layer.set_weights(w)


def dataset(tf, keras, x, y, batch, train):
    xf = to_float_input(x)[..., None]
    ds = tf.data.Dataset.from_tensor_slices((xf, y))
    if not train:
        return ds.batch(batch)
    rotate = keras.layers.RandomRotation(0.04, fill_mode="nearest")

    def augment(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.25)
        img = tf.image.random_contrast(img, 0.6, 1.4)
        return tf.clip_by_value(img, -127.0 / 127.5, 128.0 / 127.5), label

    ds = ds.shuffle(len(y), reshuffle_each_iteration=True).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch).map(lambda a, b: (rotate(a, training=True), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def convert(tf, model, x_train, rng):
    @tf.function(input_signature=[tf.TensorSpec([1, MODEL_SIZE, MODEL_SIZE, 1], tf.float32)])
    def serve(img):
        return model(img, training=False)

    def representative():
        # all-black and all-white frames pin the input range to [-1, 1] -> scale 1/127.5, zero point -1
        for g in (0, 255):
            yield [to_float_input(np.full((1, MODEL_SIZE, MODEL_SIZE, 1), g, np.uint8))]
        for i in rng.choice(len(x_train), min(400, len(x_train)), replace=False):
            yield [to_float_input(x_train[i])[None, ..., None]]

    conv = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def check_firmware_fit(tflite):
    ops = op_names(tflite)
    extra = set(ops) - FIRMWARE_OPS
    if extra:
        raise SystemExit(f"model uses ops the firmware does not register: {sorted(extra)}")
    scale, zp = input_quant(tflite)
    if abs(scale - 1 / 127.5) > 1e-3 or zp not in (-1, 0):
        raise SystemExit(f"input quantisation {scale:.6f}/{zp} does not match the firmware's grey - 128")
    return ops, scale, zp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", default=str(ROOT / "data" / "esp_crops"))
    ap.add_argument("--out", default=str(ROOT / "results" / "esp_person"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-pretrained", action="store_true", help="start from random weights (no download)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import tensorflow as tf
    import keras
    keras.utils.set_random_seed(args.seed)
    print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU") or "none (CPU)")

    x_tr, y_tr = load_crops(Path(args.crops) / "train")
    x_va, y_va = load_crops(Path(args.crops) / "val")
    if not len(y_tr) or not len(y_va):
        raise SystemExit(f"no crops under {args.crops}; run make_crops.py first")
    print(f"train {len(y_tr)} ({y_tr.sum()} person), val {len(y_va)} ({y_va.sum()} person)")

    model = build_model(keras)
    if not args.no_pretrained:
        try:
            load_imagenet_weights(keras, model)
            print("started from ImageNet MobileNet 0.25 weights")
        except Exception as e:  # offline lab PC: train from scratch instead
            print(f"ImageNet weights unavailable ({e}); training from scratch")
    model.compile(keras.optimizers.Adam(args.lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    pos = max(1, int(y_tr.sum()))
    class_weight = {0: len(y_tr) / (2 * (len(y_tr) - pos)), 1: len(y_tr) / (2 * pos)}
    model.fit(dataset(tf, keras, x_tr, y_tr, args.batch, True), validation_data=dataset(tf, keras, x_va, y_va,
              args.batch, False), epochs=args.epochs, class_weight=class_weight, callbacks=[
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=3),
        keras.callbacks.EarlyStopping("val_accuracy", patience=8, restore_best_weights=True)])
    float_acc = float(model.evaluate(dataset(tf, keras, x_va, y_va, args.batch, False), verbose=0)[1])

    tflite = convert(tf, model, x_tr, np.random.default_rng(args.seed))
    ops, scale, zp = check_firmware_fit(tflite)
    probs = person_probs(load_interpreter(tflite), x_va)
    arena = arena_estimate(tflite)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "model.keras"))
    (out / "model.tflite").write_bytes(tflite)
    (out / "person_detect_model_data.cpp").write_text(write_c_array(tflite), newline="\n")
    metrics = {
        "val_crops": int(len(y_va)), "val_person": int(y_va.sum()),
        "val_accuracy_float": float_acc,
        "val_accuracy_int8": float(((probs >= 0.5) == y_va.astype(bool)).mean()),
        "thresholds": threshold_metrics(probs, y_va),
        "ops": ops, "input_scale": scale, "input_zero_point": zp,
        "flatbuffer_bytes": len(tflite),
        "arena_estimate_bytes": arena,
        "arena_note": f"estimate = peak live activations; firmware arena is {ARENA_BYTES} bytes "
                      f"(ARENA_BYTES in detector_tflm.cpp). TFLM adds a few KB of bookkeeping; check the "
                      f"'person model: ok' line on the serial monitor after flashing.",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    if arena > ARENA_BYTES - 8 * 1024:
        print("WARNING: arena estimate is close to or above ARENA_BYTES")


if __name__ == "__main__":
    main()
