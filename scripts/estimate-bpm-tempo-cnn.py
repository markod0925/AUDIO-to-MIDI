#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Reduce TensorFlow native logging noise.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TEMPO_BPM_MIN = 20.0
TEMPO_BPM_MAX = 300.0
FEATURE_FRAME_SECONDS = 512.0 / 11025.0
LOCAL_TEMPO_FRAMES = 256
LOCAL_TEMPO_HOP_LENGTH = 32
LOCAL_TEMPO_SMOOTHING = 5
LOCAL_TEMPO_MIN_TIME_DELTA_SECONDS = 0.7
LOCAL_TEMPO_MIN_BPM_DELTA = 0.75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate global BPM from an audio file using tempo-cnn."
    )
    parser.add_argument("--input", required=False, help="Path to audio file (wav/mp3/ogg).")
    parser.add_argument("--model", default="fcn", help="tempo-cnn model name (default: fcn).")
    parser.add_argument(
        "--interpolate",
        action="store_true",
        help="Enable quadratic interpolation between tempo classes.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run as persistent JSON-lines daemon on stdin/stdout.",
    )
    parser.add_argument(
        "--local-tempo",
        action="store_true",
        help="Include local tempo map (tempo over time) in the output.",
    )
    return parser.parse_args()


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _to_error_message(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _bootstrap_tempocnn() -> tuple[Any, Any]:
    project_root = _project_root()
    tempo_cnn_root = project_root / "third_party" / "tempo_cnn"
    if not tempo_cnn_root.is_dir():
        raise FileNotFoundError(f"tempo-cnn directory not found: {tempo_cnn_root}")

    tempo_cnn_root_str = str(tempo_cnn_root)
    if tempo_cnn_root_str not in sys.path:
        sys.path.insert(0, tempo_cnn_root_str)

    from tempocnn.classifier import TempoClassifier
    from tempocnn.feature import read_features

    return TempoClassifier, read_features


def _estimate_tempo_silent(classifier: Any, features: np.ndarray, interpolate: bool) -> float:
    norm_data = classifier.normalize(features)
    prediction = classifier.model.predict(norm_data, norm_data.shape[0], verbose=0)
    averaged_prediction = np.average(prediction, axis=0)
    if interpolate:
        index, _ = classifier.quad_interpol_argmax(averaged_prediction)
    else:
        index = int(np.argmax(averaged_prediction))
    bpm = float(classifier.to_bpm(index))
    return float(np.clip(bpm, TEMPO_BPM_MIN, TEMPO_BPM_MAX))


def _smooth_series(values: np.ndarray, window_size: int) -> np.ndarray:
    if values.size <= 1:
        return values
    safe_window = max(1, int(window_size))
    if safe_window <= 1:
        return values
    if safe_window % 2 == 0:
        safe_window += 1
    kernel = np.ones(safe_window, dtype=np.float64) / safe_window
    return np.convolve(values, kernel, mode="same")


def _compress_tempo_map(raw_points: list[dict[str, float]]) -> list[dict[str, float]]:
    if not raw_points:
        return []

    compressed = [raw_points[0]]
    for point in raw_points[1:]:
        last = compressed[-1]
        time_delta = point["time"] - last["time"]
        bpm_delta = abs(point["bpm"] - last["bpm"])
        if time_delta < LOCAL_TEMPO_MIN_TIME_DELTA_SECONDS and bpm_delta < LOCAL_TEMPO_MIN_BPM_DELTA:
            continue
        compressed.append(point)

    return compressed


def _estimate_local_tempo_map(classifier: Any, read_features_fn: Any, input_path: Path) -> list[dict[str, float]]:
    local_features = read_features_fn(
        str(input_path),
        frames=LOCAL_TEMPO_FRAMES,
        hop_length=LOCAL_TEMPO_HOP_LENGTH,
        zero_pad=True,
    )
    norm_data = classifier.normalize(local_features)
    prediction = classifier.model.predict(norm_data, norm_data.shape[0], verbose=0)
    if prediction.ndim != 2 or prediction.shape[0] == 0:
        return []

    max_predictions = np.argmax(prediction, axis=1)
    local_tempi = np.asarray(classifier.to_bpm(max_predictions), dtype=np.float64)
    local_tempi = np.clip(local_tempi, TEMPO_BPM_MIN, TEMPO_BPM_MAX)
    local_tempi = _smooth_series(local_tempi, LOCAL_TEMPO_SMOOTHING)
    local_tempi = np.clip(local_tempi, TEMPO_BPM_MIN, TEMPO_BPM_MAX)

    hop_seconds = LOCAL_TEMPO_HOP_LENGTH * FEATURE_FRAME_SECONDS
    raw_points: list[dict[str, float]] = []
    for index, bpm in enumerate(local_tempi):
        if not np.isfinite(bpm):
            continue
        raw_points.append(
            {
                "time": round(float(index) * hop_seconds, 6),
                "bpm": round(float(bpm), 6),
            }
        )

    return _compress_tempo_map(raw_points)


def _estimate_bpm(
    input_path: Path,
    model: str,
    interpolate: bool,
    include_local_tempo: bool,
    classifier_cache: dict[str, Any],
    tempo_classifier_type: Any,
    read_features_fn: Any,
) -> dict[str, Any]:
    resolved_path = input_path.resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {resolved_path}")

    classifier = classifier_cache.get(model)
    if classifier is None:
        classifier = tempo_classifier_type(model)
        classifier_cache[model] = classifier

    features = read_features_fn(str(resolved_path))
    bpm = _estimate_tempo_silent(classifier, features, interpolate)
    result: dict[str, Any] = {"bpm": bpm}
    if include_local_tempo:
        result["tempo_map"] = _estimate_local_tempo_map(classifier, read_features_fn, resolved_path)
    return result


def run_single_shot(args: argparse.Namespace) -> int:
    if not str(args.input or "").strip():
        print("Missing required --input argument.", file=sys.stderr)
        return 1

    try:
        TempoClassifier, read_features = _bootstrap_tempocnn()
    except Exception as exc:
        print(
            "Failed to import tempo-cnn dependencies. "
            "Install Python requirements from third_party/tempo_cnn/requirements.txt. "
            f"Details: {_to_error_message(exc)}",
            file=sys.stderr,
        )
        return 1

    try:
        result = _estimate_bpm(
            input_path=Path(args.input),
            model=args.model,
            interpolate=bool(args.interpolate),
            include_local_tempo=bool(args.local_tempo),
            classifier_cache={},
            tempo_classifier_type=TempoClassifier,
            read_features_fn=read_features,
        )
    except Exception as exc:
        print(
            f"tempo-cnn BPM estimation failed: {_to_error_message(exc)}",
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "bpm": result["bpm"],
                "model": args.model,
                "interpolate": bool(args.interpolate),
                **({"tempo_map": result.get("tempo_map", [])} if bool(args.local_tempo) else {}),
            }
        )
    )
    return 0


def run_daemon() -> int:
    try:
        TempoClassifier, read_features = _bootstrap_tempocnn()
    except Exception as exc:
        print(
            json.dumps(
                {
                    "id": None,
                    "ok": False,
                    "error": "Failed to import tempo-cnn dependencies. "
                    "Install Python requirements from third_party/tempo_cnn/requirements.txt. "
                    f"Details: {_to_error_message(exc)}",
                }
            ),
            flush=True,
        )
        return 1

    classifier_cache: dict[str, Any] = {}

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        response_id: Any = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Request payload must be a JSON object.")

            response_id = request.get("id")
            if request.get("command") == "shutdown":
                print(json.dumps({"id": response_id, "ok": True, "shutdown": True}), flush=True)
                break

            input_path_raw = str(request.get("input") or "").strip()
            model = str(request.get("model") or "fcn").strip() or "fcn"
            interpolate = bool(request.get("interpolate", False))
            include_local_tempo = bool(request.get("local_tempo", False))
            if not input_path_raw:
                raise ValueError("Missing input path.")

            result = _estimate_bpm(
                input_path=Path(input_path_raw),
                model=model,
                interpolate=interpolate,
                include_local_tempo=include_local_tempo,
                classifier_cache=classifier_cache,
                tempo_classifier_type=TempoClassifier,
                read_features_fn=read_features,
            )
            print(
                json.dumps(
                    {
                        "id": response_id,
                        "ok": True,
                        "bpm": result["bpm"],
                        "model": model,
                        "interpolate": interpolate,
                        **({"tempo_map": result.get("tempo_map", [])} if include_local_tempo else {}),
                    }
                ),
                flush=True,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "id": response_id,
                        "ok": False,
                        "error": _to_error_message(exc),
                    }
                ),
                flush=True,
            )

    return 0


def main() -> int:
    args = parse_args()
    if args.daemon:
        return run_daemon()

    return run_single_shot(args)


if __name__ == "__main__":
    raise SystemExit(main())
