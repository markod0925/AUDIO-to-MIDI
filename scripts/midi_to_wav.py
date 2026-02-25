#!/usr/bin/env python3
"""Convert a MIDI file to a WAV waveform using FluidSynth via pretty_midi."""

import argparse
import inspect
import os
import sys
import warnings
from pathlib import Path
from typing import Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render a MIDI file to WAV using FluidSynth.\n\n"
            "Example:\n"
            "  python3 scripts/midi_to_wav.py "
            "--input song.mid --output song.wav --sf2 soundfont.sf2 --sample-rate 22050"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Path to input MIDI file (.mid/.midi).")
    parser.add_argument("--output", required=True, help="Path to output WAV file.")
    parser.add_argument(
        "--sf2",
        default=None,
        help=(
            "Path to SoundFont (.sf2). "
            "If omitted, SOUNDFONT_PATH environment variable is used."
        ),
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=22050,
        help="Output sample rate in Hz (default: 22050).",
    )
    parser.add_argument(
        "--subtype",
        default="PCM_16",
        help="SoundFile WAV subtype (default: PCM_16).",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize waveform peak to 1.0 before writing.",
    )
    return parser.parse_args()


def _to_error_message(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _resolve_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    sf2_candidate = args.sf2 if args.sf2 else os.environ.get("SOUNDFONT_PATH", "")
    if not str(sf2_candidate).strip():
        raise ValueError(
            "Missing SoundFont. Pass --sf2 /path/to/soundfont.sf2 "
            "or set SOUNDFONT_PATH."
        )
    sf2_path = Path(sf2_candidate).expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input MIDI file not found: {input_path}")
    if input_path.suffix.lower() not in {".mid", ".midi"}:
        raise ValueError(f"Unsupported input extension: {input_path.suffix}")
    if not sf2_path.is_file():
        raise FileNotFoundError(f"SoundFont file not found: {sf2_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return input_path, output_path, sf2_path


def _import_dependencies():
    try:
        import numpy as np
        import pretty_midi
        import soundfile as sf
        import fluidsynth
    except Exception as exc:
        raise RuntimeError(
            "Missing Python dependencies. Install with:\n"
            f"  {sys.executable} -m pip install pretty_midi pyfluidsynth soundfile numpy"
        ) from exc
    return np, pretty_midi, sf, fluidsynth


def _safe_synth_delete(synth: object) -> None:
    delete_fn = getattr(synth, "delete", None)
    if callable(delete_fn):
        delete_fn()


def _render_midi_audio(
    midi: object,
    pretty_midi_module: object,
    fluidsynth_module: object,
    sample_rate: int,
    sf2_path: Path,
):
    fs = int(sample_rate)
    signature = inspect.signature(pretty_midi_module.PrettyMIDI.fluidsynth)
    supports_synthesizer = "synthesizer" in signature.parameters

    if supports_synthesizer:
        synth = None
        try:
            synth = fluidsynth_module.Synth(samplerate=fs)
            sfid = synth.sfload(str(sf2_path))
            return midi.fluidsynth(fs=fs, synthesizer=synth, sfid=sfid)
        finally:
            if synth is not None:
                _safe_synth_delete(synth)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*sf2_path.*")
        return midi.fluidsynth(fs=fs, sf2_path=str(sf2_path))


def run() -> int:
    args = parse_args()
    if args.sample_rate <= 0:
        print("--sample-rate must be > 0.", file=sys.stderr)
        return 1

    try:
        input_path, output_path, sf2_path = _resolve_paths(args)
    except Exception as exc:
        print(_to_error_message(exc), file=sys.stderr)
        return 1

    try:
        np, pretty_midi, sf, fluidsynth = _import_dependencies()
    except Exception as exc:
        print(_to_error_message(exc), file=sys.stderr)
        return 1

    try:
        midi = pretty_midi.PrettyMIDI(str(input_path))
        audio = _render_midi_audio(
            midi=midi,
            pretty_midi_module=pretty_midi,
            fluidsynth_module=fluidsynth,
            sample_rate=int(args.sample_rate),
            sf2_path=sf2_path,
        )
    except Exception as exc:
        print(
            "MIDI rendering failed. Ensure FluidSynth runtime is installed.\n"
            f"Details: {_to_error_message(exc)}",
            file=sys.stderr,
        )
        return 1

    if audio is None or len(audio) == 0:
        print("Rendered audio is empty.", file=sys.stderr)
        return 1

    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.0 and bool(args.normalize):
        audio = audio / peak
    elif peak > 1.0:
        print(
            f"Warning: peak amplitude {peak:.4f} exceeds 1.0, clipping to [-1, 1].",
            file=sys.stderr,
        )
        audio = np.clip(audio, -1.0, 1.0)

    try:
        sf.write(str(output_path), audio, int(args.sample_rate), subtype=str(args.subtype))
    except Exception as exc:
        print(
            f"WAV writing failed: {_to_error_message(exc)}",
            file=sys.stderr,
        )
        return 1

    print(
        f"Rendered WAV: {output_path}\n"
        f"Input MIDI: {input_path}\n"
        f"SoundFont: {sf2_path}\n"
        f"Sample rate: {int(args.sample_rate)} Hz\n"
        f"Samples: {audio.shape[0]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
