# Audio->MIDI Converter with Tempo-CNN C++/ONNX Runtime

This repository includes original work to migrate Tempo-CNN/TensorFlow BPM estimation into a native C++/ONNX pipeline.
The result is a runtime that is faster to execute and leaner to integrate in downstream projects, because it avoids shipping a full Python/TensorFlow stack for inference.
NeuralNote C++ preset tuning is also handled with a custom Welch-based optimization workflow (audio-domain objective),
so converter defaults are selected from measurable spectral similarity on the provided dataset.

The project includes:

- Legacy converter (Basic Pitch pipeline)
- NeuralNote converter (C++ sidecar pipeline)
- CLI tooling (`bin/convert-audio-to-midi.mjs`)
- A/B tuning utility (`scripts/ab-compare-neuralnote.mjs`)
- NeuralNote C++ core (`third_party/neuralnote_core`)
- Tempo-CNN BPM estimator (`third_party/tempo_cnn`)
- Tempo-CNN C++ ONNX core (`third_party/tempocnn_core`)
- Model assets (`assets/models/basic-pitch`, `third_party/neuralnote_core/modeldata`)

## Quick Start

```bash
npm install
npm run build:nn:cli
npm run build:tempo:cli
python3 -m pip install -r third_party/tempo_cnn/requirements.txt
# optional, if fcn.onnx is missing
# python3 -m pip install tf2onnx onnx onnxruntime
# python3 scripts/convert-tempocnn-model-to-onnx.py
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --mode neuralnote
```

The converter estimates BPM with Tempo-CNN and applies it to conversion outputs (Legacy and NeuralNote),
writing tempo metadata (`tempoBpm` + optional local `tempoMap`) into generated MIDI files.
By default, it also normalizes MIDI note timeline to source audio duration (`--force-midi-duration true`).

## Original Contributions and Reusable Native Components

This repo contains custom/native integration work focused on production reuse:

- Tempo-CNN inference ported to C++/ONNX (`third_party/tempocnn_core`) with ONNX Runtime backend.
- Unified CLI/runtime wiring for both transcription and tempo estimation in Node workflows.
- Reduced integration footprint for consumers that only need native inference binaries/libraries.

Compiled/importable native artifacts:

- Tempo BPM CLI:
  - Linux: `third_party/tempocnn_core/bin/tempo_cnn_cli`
  - Windows: `third_party/tempocnn_core/bin/tempo_cnn_cli.exe`
- NeuralNote transcription CLI:
  - Linux: `third_party/neuralnote_core/bin/nn_transcriber_cli`
  - Windows: `third_party/neuralnote_core/bin/nn_transcriber_cli.exe`
- ONNX Runtime shared libraries (directly reusable by external projects):
  - Android ARM64: `third_party/onnxruntime/android-arm64-v8a/lib/libonnxruntime.so`
  - Linux x64: `third_party/onnxruntime/linux-x64/lib/libonnxruntime.so`
  - Windows x64: `third_party/onnxruntime/windows-x64/lib/onnxruntime.dll` (+ `onnxruntime.lib` import library)

Native library targets exposed by CMake and reusable in other projects:

- `tempocnn_core` (`third_party/tempocnn_core/CMakeLists.txt`)
- `neuralnote_core` (`third_party/neuralnote_core/CMakeLists.txt`)

## BPM Estimation (Tempo-CNN)

The default backend is `onnx` (`third_party/tempocnn_core/bin/tempo_cnn_cli`, on Windows `tempo_cnn_cli.exe`) and runs in one-shot mode (no daemon).
ONNX preprocessing uses `ffmpeg` for audio decode/resample to `11025 Hz`, with automatic fallback to JS decode if `ffmpeg` is unavailable.
Estimated BPM/tempo-map are then passed to the converter and embedded in MIDI tempo metadata.

You can control BPM handling with:

```bash
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --mode neuralnote --tempo-model fcn --tempo-interpolate true
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --tempo-bpm 128
```

Duration sync defaults (single conversion CLI):

- `--force-midi-duration true` (default)
- `--midi-duration-tolerance-sec 0.01` (default)

The same defaults are applied in batch conversion (`scripts/convert-all-mp3-to-midi.mjs`).

Batch conversion (all MP3 files in `Audio/mp3` or `audio/mp3`) also uses estimated BPM:

```bash
npm run convert:audio:midi:all-mp3
```

ONNX backend path overrides:

```bash
node bin/convert-audio-to-midi.mjs \
  --input ./sample.mp3 \
  --output ./sample.mid \
  --tempo-backend onnx \
  --tempo-cli-bin third_party/tempocnn_core/bin/tempo_cnn_cli \
  --tempo-model-onnx third_party/tempo_cnn/tempocnn/models/fcn.onnx \
  --tempo-onnx-lib-dir third_party/onnxruntime/linux-x64/lib
```

On Windows, use:

- `--tempo-cli-bin third_party/tempocnn_core/bin/tempo_cnn_cli.exe`
- `--tempo-onnx-lib-dir third_party/onnxruntime/windows-x64/lib`

Install ONNX Runtime for Windows (headers + `onnxruntime.dll` + `onnxruntime.lib`):

```bash
npm run setup:onnx:windows
```

Optional:

```bash
node scripts/setup-onnxruntime-windows.mjs --version 1.14.1 --force
```

This setup also downloads `onnxruntime.pdb` (debug symbols) under:

- `third_party/onnxruntime/windows-x64/lib/onnxruntime.pdb`

Note: `onnxruntime.pdb` is large and should not be committed to GitHub; it is ignored in `.gitignore`.

## SoundFont Download (not stored in repo)

`soundfonts/` should not be committed with large `.sf2/.sf3` assets. Right now it contains only a .sf3 file large enough to be committed in the project.

Recommended source for `MuseScore_General`:

- SoundFont file (official MuseScore mirror, `.sf3`): `https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3`
- License file: `https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General_License.md`

License: `MIT` (also embedded in `MuseScore_General.sf3` metadata: `Released under the MIT license`).

Note: scripts in this repo use `--sf2` naming for the argument, but FluidSynth can also work with `.sf3` on modern setups.

## MIDI Render + Welch Comparison

The CLI can optionally render generated MIDI to WAV (using SoundFont + FluidSynth) and compare spectral density
against the source audio via Welch PSD.

```bash
node bin/convert-audio-to-midi.mjs \
  --input audio/mp3/Deeh.mp3 \
  --output /tmp/Deeh.mid \
  --mode neuralnote \
  --tempo-estimation false \
  --compare-welch true \
  --sf2 soundfonts/MuseScore_General.sf3 \
  --midi-to-wav-python ./.venv-tempo/bin/python
```

Outputs:

- Rendered WAV: `/tmp/Deeh.render.wav` (or custom `--compare-wav-output`)
- Welch report JSON: `/tmp/Deeh.mid.welch.json` (or custom `--welch-report`)

## Preset Optimization Workflow (Welch 1-3000 Hz)

To optimize NeuralNote converter parameters automatically:

```bash
npm run optimize:audio:midi:welch -- \
  --sf2 soundfonts/MuseScore_General.sf3 \
  --midi-to-wav-python ./.venv-tempo/bin/python \
  --iterations 24
```

The workflow:

- Uses ONNX/C++ models only: `tempo_cnn_cli` for BPM and `nn_transcriber_cli` (NeuralNote) for audio->MIDI.
- Estimates variable tempo with Tempo-CNN ONNX.
- Compares global BPM vs variable BPM: if global BPM is within `mean(tempoMap) +/- 3*std(tempoMap)`, it keeps global BPM (constant tempo).
- Quantizes BPM values with configurable decimal steps (default `10`), clamp `40..200`.
- Runs two-stage optimization: `coarse` (wide exploration) + `refine` (best-candidate refinement).
- Converts audio->MIDI with candidate NeuralNote presets.
- Rescales MIDI to match source duration (`--force-midi-duration`).
- Renders MIDI->WAV.
- Synchronizes signals via dominant-harmonics correlation (`--sync-strategy harmonic`) before comparison.
- Compares Welch spectra only in the `1-3000 Hz` range.
- Enforces source/rendered duration tolerance (`--duration-tolerance-sec`), discarding out-of-tolerance candidates.
- Selects the preset that minimizes the target objective.

Note: the harmonic sync in this section is the alignment used for spectral comparison during optimization.
It is separate from conversion-time MIDI duration normalization, which is enabled by default in converter CLI and batch scripts.

Main outputs:

- `reports/welch-optimization/<timestamp>/summary.json`
- `reports/welch-optimization/<timestamp>/best-preset.json`

## NeuralNote C++ Parameter Optimization (Welch-based)

Important: the parameters integrated in the converter are derived from the Welch-based optimization workflow
(`scripts/optimize-conversion-welch.mjs`), not from the legacy-vs-neuralnote A/B ranking script.

Source of the 7 MP3 files used for tuning in this repo (`audio/mp3`): Suno (`not commercial use`).

Current tuned parameters written in the converter (see `src/neuralnote.mjs`, `NEURALNOTE_CLI_PRESET_DEFAULTS`):

- `noteSensitivity: 0.671`
- `splitSensitivity: 0.825`
- `minNoteDurationMs: 8`
- `melodiaTrick: false`
- `minPitchHz: 1`
- `maxPitchHz: 3000`
- `energyTolerance: 21`

How Welch optimization is performed (high level):

- For each input track, the pipeline estimates tempo (Tempo-CNN ONNX/C++) and generates candidate MIDI outputs with different NeuralNote presets.
- Each candidate MIDI is rendered to WAV (SoundFont + FluidSynth), then aligned to source audio (dominant-harmonics sync).
- Source and rendered audio are compared in frequency domain using Welch PSD, limited to `1-3000 Hz`.
- The objective minimizes spectral distance metrics (cosine/RMSE/MAE-based score path in the script), while enforcing duration consistency (`--duration-tolerance-sec`).
- Search is two-stage: `coarse` exploration followed by `refine` around best candidates, with deterministic RNG via `--seed`.
- The best preset is persisted to `best-preset.json`, and can be promoted to converter defaults.

How to re-run Welch optimization on other MP3 files:

1. Put files in `audio/mp3` (or pass `--input-dir`).
2. Run:

```bash
npm run optimize:audio:midi:welch -- \
  --input-dir audio/mp3 \
  --output-dir reports/welch-optimization/<timestamp> \
  --sf2 soundfonts/MuseScore_General.sf3 \
  --midi-to-wav-python ./.venv-tempo/bin/python \
  --iterations 24 \
  --seed 20260225
```

Generated artifacts:

- `reports/welch-optimization/<timestamp>/summary.json`
- `reports/welch-optimization/<timestamp>/best-preset.json`

To apply the optimized preset in conversion runs:

- pass CLI overrides (`--nn-note-sensitivity`, `--nn-split-sensitivity`, `--nn-min-note-ms`, `--nn-melodia-trick`, `--nn-min-pitch-hz`, `--nn-max-pitch-hz`, `--nn-energy-tolerance`), or
- update `NEURALNOTE_CLI_PRESET_DEFAULTS` in `src/neuralnote.mjs`.

## Audio Diagnostics UI

UI is available in `ui/audio-diagnostics` with a local server:

```bash
npm run ui:audio:diagnostics
```

Then open `http://localhost:4173`.

The UI automatically loads complete sets from:

- `audio/mp3/*.mp3`
- `audio/midi/legacy/*.mid`
- `audio/midi/neuralnote/*.mid`
- `audio/midi/cli/*.mid`

Each MIDI file must have the same sanitized basename as the related MP3 (example: `My Song.mp3` -> `My_Song.mid`).

Features:

- Synchronized playback of 4 tracks (MP3 + 3 MIDI) with seamless track switching during playback.
- Real-time spectrogram for all tracks, including tracks not currently selected for audio output.
- Live per-track diagnostics: top 10 peaks (frequency, note/pitch), duration, BPM.
- MP3 BPM computed through Tempo-CNN (`/api/tempo-bpm`).
- Explicit Tempo-CNN runtime metadata in UI (source/backend label and local tempo-map point count for MP3).

### Audio Diagnostics UI with Compiled Tempo-CNN C++ Runtime

`scripts/run-audio-diagnostics-ui.mjs` now supports explicit runtime configuration for the compiled Tempo-CNN C++ backend:

```bash
node scripts/run-audio-diagnostics-ui.mjs \
  --tempo-backend cpp \
  --tempo-cli-bin third_party/tempocnn_core/bin/tempo_cnn_cli \
  --tempo-model-onnx third_party/tempo_cnn/tempocnn/models/fcn.onnx \
  --tempo-onnx-lib-dir third_party/onnxruntime/linux-x64/lib \
  --tempo-interpolate true \
  --tempo-local-map true \
  --tempo-use-ffmpeg true
```

Supported flags:

- `--tempo-backend <onnx|cpp|legacy>`
- `--tempo-cli-bin <path>`
- `--tempo-model-onnx <path>`
- `--tempo-onnx-lib-dir <path>`
- `--tempo-interpolate <true|false>`
- `--tempo-local-map <true|false>`
- `--tempo-use-ffmpeg <true|false>`

## Third-party Packages References

### Node.js dependencies (`package.json`)

- `@spotify/basic-pitch` (Spotify Basic Pitch, audio->MIDI): https://github.com/spotify/basic-pitch | License: Apache-2.0
- `@tensorflow/tfjs` (TensorFlow.js runtime): https://github.com/tensorflow/tfjs | License: Apache-2.0
- `@tensorflow/tfjs-node` (TensorFlow.js Node backend): https://github.com/tensorflow/tfjs | License: Apache-2.0
- `@tonejs/midi` (MIDI parser/writer): https://github.com/Tonejs/Midi | License: MIT
- `audio-decode` (audio decoding utility): https://github.com/audiojs/audio-decode | License: MIT
- `@mapbox/node-pre-gyp` (native package install helper, pinned via override): https://github.com/mapbox/node-pre-gyp | License: BSD-3-Clause
- `tar` (archive utility, pinned via override): https://github.com/isaacs/node-tar | License: BlueOak-1.0.0

### Python dependencies

- Tempo-CNN requirements (`third_party/tempo_cnn/requirements.txt`):
  - `jams`: https://github.com/marl/jams | License: see upstream package metadata
  - `librosa`: https://github.com/librosa/librosa | License: see upstream package metadata
  - `matplotlib`: https://github.com/matplotlib/matplotlib | License: see upstream package metadata
  - `scipy`: https://github.com/scipy/scipy | License: see upstream package metadata
  - `setuptools`: https://github.com/pypa/setuptools | License: see upstream package metadata
  - `tensorflow==2.17.0`: https://github.com/tensorflow/tensorflow | License: Apache-2.0
- MIDI render helper (`scripts/midi_to_wav.py`):
  - `pretty_midi`: https://github.com/craffel/pretty-midi | License: see upstream package metadata
  - `pyfluidsynth`: https://github.com/nwhitehead/pyfluidsynth | License: see upstream package metadata
  - `soundfile`: https://github.com/bastibe/python-soundfile | License: see upstream package metadata
  - `numpy`: https://github.com/numpy/numpy | License: see upstream package metadata
- Optional ONNX conversion/validation helper (`scripts/convert-tempocnn-model-to-onnx.py`):
  - `tf2onnx`: https://github.com/onnx/tensorflow-onnx | License: see upstream package metadata
  - `onnx`: https://github.com/onnx/onnx | License: Apache-2.0
  - `onnxruntime` (Python package): https://github.com/microsoft/onnxruntime | License: MIT

### Vendored/embedded third-party components

- Tempo-CNN upstream project (vendored in `third_party/tempo_cnn`): https://github.com/hendriks73/tempo-cnn | License: AGPL-3.0
- ONNX Runtime binaries/headers (in `third_party/onnxruntime`): https://github.com/microsoft/onnxruntime | License: MIT
- RTNeural (in `third_party/neuralnote_core/vendor/RTNeural`): https://github.com/jatinchowdhury18/RTNeural | License: see upstream project license
- Eigen (in `third_party/neuralnote_core/vendor/modules/Eigen`): https://eigen.tuxfamily.org/ | License: MPL-2.0
- nlohmann/json (in `third_party/neuralnote_core/vendor/modules/json`): https://github.com/nlohmann/json | License: MIT

### External runtime tools

- `ffmpeg` (audio decode/resample for Tempo-CNN ONNX path): https://ffmpeg.org/ | License: LGPL/GPL (build-dependent)
- FluidSynth (MIDI synthesis backend for WAV rendering): https://github.com/FluidSynth/fluidsynth | License: LGPL-2.1-or-later

## Notes

- This is a bootstrap/template output; adjust package name/version and CI as needed.
- NeuralNote runtime uses ONNX Runtime shared libraries under `third_party/onnxruntime`.
- Tempo-CNN upstream license is AGPLv3 (`third_party/tempo_cnn/LICENSE`).
