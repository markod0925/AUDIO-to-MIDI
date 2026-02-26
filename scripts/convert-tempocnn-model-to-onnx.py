#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert TempoCNN Keras model (.h5) to ONNX.")
    parser.add_argument(
        "--input-h5",
        default="third_party/tempo_cnn/tempocnn/models/fcn.h5",
        help="Path to source Keras model (.h5).",
    )
    parser.add_argument(
        "--output-onnx",
        default="third_party/tempo_cnn/tempocnn/models/fcn.onnx",
        help="Path to output ONNX model.",
    )
    parser.add_argument("--opset", type=int, default=14, help="ONNX opset version.")
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=3,
        help="Number of random batches to compare between TF and ONNX runtime.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for verification.")
    parser.add_argument(
        "--max-abs-diff",
        type=float,
        default=1e-4,
        help="Maximum allowed absolute difference between TF and ONNX outputs.",
    )
    return parser.parse_args()


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()

    input_h5 = Path(args.input_h5).resolve()
    output_onnx = Path(args.output_onnx).resolve()
    if not input_h5.is_file():
        raise FileNotFoundError(f"Input model not found: {input_h5}")

    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is required for conversion. Install requirements from third_party/tempo_cnn/requirements.txt"
        ) from exc

    try:
        import tf2onnx
    except Exception as exc:
        raise RuntimeError(
            "tf2onnx is required for conversion. Install it (e.g. pip install tf2onnx onnx onnxruntime)."
        ) from exc

    try:
        import onnxruntime as ort
    except Exception as exc:
        raise RuntimeError(
            "onnxruntime Python package is required for verification. Install it with pip."
        ) from exc

    model = tf.keras.models.load_model(str(input_h5), compile=False)

    input_signature = [
        tf.TensorSpec(
            shape=(None, 40, 256, 1),
            dtype=tf.float32,
            name=(model.inputs[0].name.split(":", 1)[0] if model.inputs else "input"),
        )
    ]

    ensure_parent_dir(output_onnx)
    _, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=args.opset,
        output_path=str(output_onnx),
    )

    sess = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(args.seed)
    max_abs_diff = 0.0
    sample_diffs: list[float] = []

    for index in range(max(1, int(args.verify_samples))):
        batch_size = 1 + (index % 3)
        x = rng.random((batch_size, 40, 256, 1), dtype=np.float32)

        tf_out = model(x, training=False).numpy()
        onnx_out = sess.run(None, {input_name: x})[0]

        diff = float(np.max(np.abs(tf_out - onnx_out)))
        sample_diffs.append(diff)
        max_abs_diff = max(max_abs_diff, diff)

    if max_abs_diff > float(args.max_abs_diff):
        raise RuntimeError(
            f"Verification failed: max abs diff {max_abs_diff:.8f} exceeds limit {args.max_abs_diff:.8f}."
        )

    print(
        json.dumps(
            {
                "input_h5": str(input_h5),
                "output_onnx": str(output_onnx),
                "opset": int(args.opset),
                "verify_samples": len(sample_diffs),
                "sample_max_abs_diff": sample_diffs,
                "max_abs_diff": max_abs_diff,
                "status": "ok",
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
