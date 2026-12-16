"""Compare the model now in the firmware with the newly trained one on the val crops, fed like the camera.

    python detector/esp/eval_old_vs_new.py
    python detector/esp/eval_old_vs_new.py --crops detector/data/esp_crops/val --new detector/results/esp_person/model.tflite
"""
import argparse
from pathlib import Path

from esp_common import (input_quant, load_crops, load_interpreter, patch_quantized_dimension, person_probs,
                        read_c_array, threshold_metrics)

ROOT = Path(__file__).resolve().parents[2]
OLD_CPP = ROOT / "firmware" / "src" / "sender" / "tflm" / "person_detect_model_data.cpp"
THRESHOLDS = ("0.5", "0.55", "0.65", "0.85")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", default=str(ROOT / "detector" / "data" / "esp_crops" / "val"))
    ap.add_argument("--old", default=str(OLD_CPP), help="person_detect_model_data.cpp of the current firmware")
    ap.add_argument("--new", default=str(ROOT / "detector" / "results" / "esp_person" / "model.tflite"))
    args = ap.parse_args()

    x, y = load_crops(args.crops)
    if not len(y):
        raise SystemExit(f"no crops under {args.crops}")
    old, n = patch_quantized_dimension(read_c_array(Path(args.old).read_text()))
    print(f"old model: patched quantized_dimension in {n} tensors")
    models = {"old (VWW)": old, "new": Path(args.new).read_bytes()}

    print(f"{len(y)} val crops: {int(y.sum())} person, {int((y == 0).sum())} background\n")
    header = f"{'model':<10} {'in scale/zp':<14} {'acc@0.5':>8} " + " ".join(
        f"{'P@' + t:>7} {'R@' + t:>7}" for t in THRESHOLDS)
    print(header)
    print("-" * len(header))
    for name, data in models.items():
        probs = person_probs(load_interpreter(data), x)
        m = threshold_metrics(probs, y)
        scale, zp = input_quant(data)
        row = f"{name:<10} {f'{scale:.5f}/{zp}':<14} {m['0.5']['accuracy']:>8.3f} "
        row += " ".join(f"{m[t]['precision']:>7.3f} {m[t]['recall']:>7.3f}" for t in THRESHOLDS)
        print(row)
        print(f"{'':<10} mean P(person): person crops {probs[y == 1].mean():.2f}, "
              f"background crops {probs[y == 0].mean():.2f}")
    print("\nFirmware threshold is DET_PERSON_MIN = 0.55 (detector_tflm.cpp).")


if __name__ == "__main__":
    main()
