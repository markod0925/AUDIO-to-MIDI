# GuitarHelio Audio->MIDI Converter (Standalone Bootstrap)

This repository bootstrap was generated from GuitarHelio and includes:

- Legacy converter (Basic Pitch pipeline)
- NeuralNote converter (C++ sidecar pipeline)
- CLI tooling (`bin/convert-audio-to-midi.mjs`)
- A/B tuning utility (`scripts/ab-compare-neuralnote.mjs`)
- NeuralNote C++ core (`third_party/neuralnote_core`)
- Tempo-CNN BPM estimator (`third_party/tempo_cnn`)
- Model assets (`assets/models/basic-pitch`, `third_party/neuralnote_core/modeldata`)

## Quick start

```bash
npm install
npm run build:nn:cli
python3 -m pip install -r third_party/tempo_cnn/requirements.txt
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --mode legacy
```

The converter now estimates BPM with Tempo-CNN and writes it in MIDI tempo metadata.

## BPM Estimation (Tempo-CNN)

The CLI uses `scripts/estimate-bpm-tempo-cnn.py`, which wraps the integrated Tempo-CNN framework.
Tempo-CNN upstream supports Python `>=3.9,<3.12`.
Tempo-CNN now runs through a persistent daemon process by default, so the first BPM estimation is expensive but the following ones are much faster.
Set `TEMPO_CNN_DAEMON=0` to force one-shot mode.

You can control BPM handling with:

```bash
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --mode legacy --tempo-estimation true
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --mode neuralnote --tempo-model fcn --tempo-interpolate true
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --tempo-bpm 128
```

Batch conversion (all mp3 in `Audio/mp3` or `audio/mp3`) also uses estimated BPM:

```bash
npm run convert:audio:midi:all-mp3
```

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
  --sf2 soundfonts/MuseScore_General.sf2 \
  --midi-to-wav-python ./.venv-tempo/bin/python
```

Outputs:

- Rendered WAV: `/tmp/Deeh.render.wav` (or custom `--compare-wav-output`)
- Welch report JSON: `/tmp/Deeh.mid.welch.json` (or custom `--welch-report`)

## Preset Optimization Workflow (Welch 1-3000 Hz)

Per ottimizzare automaticamente i parametri del convertitore NeuralNote:

```bash
npm run optimize:audio:midi:welch -- \
  --sf2 soundfonts/MuseScore_General.sf2 \
  --midi-to-wav-python ./.venv-tempo/bin/python \
  --tempo-python ./.venv-tempo/bin/python \
  --iterations 24
```

Il workflow:

- Stima tempo variabile con Tempo-CNN.
- Confronta BPM globale vs BPM variabile: se il BPM globale cade in `mean(tempoMap) ± 3*std(tempoMap)`, usa BPM globale (tempo costante).
- Quantizza i BPM su step decimale configurabile (default `10`), clamp `40..200`.
- Converte audio->MIDI con preset candidati.
- Riscala il MIDI per forzare la durata verso quella del file originale (`--force-midi-duration`).
- Renderizza MIDI->WAV.
- Sincronizza i segnali tramite correlazione su armoniche dominanti (`--sync-strategy harmonic`) prima del confronto.
- Confronta gli spettri Welch solo nel range `1-3000 Hz`.
- Richiede che la durata audio originale/rendered coincida entro una tolleranza configurabile (`--duration-tolerance-sec`), scartando i candidati fuori soglia.
- Seleziona il preset con obiettivo minimo.

Output principali:

- `reports/welch-optimization/<timestamp>/summary.json`
- `reports/welch-optimization/<timestamp>/best-preset.json`

## Interfaccia Grafica Diagnostica

UI disponibile in `ui/audio-diagnostics` con server locale:

```bash
npm run ui:audio:diagnostics
```

Poi apri `http://localhost:4173`.

La UI carica automaticamente set completi in:

- `audio/mp3/*.mp3`
- `audio/midi/legacy/*.mid`
- `audio/midi/neuralnote/*.mid`
- `audio/midi/cli/*.mid`

Ogni file MIDI deve avere lo stesso basename sanitizzato del relativo MP3 (es. `My Song.mp3` -> `My_Song.mid`).

Funzionalità:

- Playback sincronizzato di 4 tracce (MP3 + 3 MIDI) con switch continuo tra tracce durante la riproduzione.
- Spettrogramma in tempo reale per tutte le tracce, anche non selezionate in uscita audio.
- Diagnostica live per traccia: top 10 picchi (frequenza, altezza/note), durata, BPM.
- BPM MP3 calcolato via Tempo-CNN (`/api/tempo-bpm`).

## Notes

- This is a bootstrap/template output; tune package name/version and CI as needed.
- NeuralNote runtime uses ONNX Runtime shared libraries under `third_party/neuralnote_core/onnxruntime`.
- Tempo-CNN upstream license is AGPLv3 (`third_party/tempo_cnn/LICENSE`).
