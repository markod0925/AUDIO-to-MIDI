# GuitarHelio Audio->MIDI Converter (Standalone Bootstrap)

This repository bootstrap was generated from GuitarHelio and includes:

- Legacy converter (Basic Pitch pipeline)
- NeuralNote converter (C++ sidecar pipeline)
- CLI tooling (`bin/convert-audio-to-midi.mjs`)
- A/B tuning utility (`scripts/ab-compare-neuralnote.mjs`)
- NeuralNote C++ core (`third_party/neuralnote_core`)
- Model assets (`assets/models/basic-pitch`, `third_party/neuralnote_core/modeldata`)

## Quick start

```bash
npm install
npm run build:nn:cli
npm run convert:audio:midi -- --input ./sample.mp3 --output ./sample.mid --mode legacy
```

## Notes

- This is a bootstrap/template output; tune package name/version and CI as needed.
- NeuralNote runtime uses ONNX Runtime shared libraries under `third_party/neuralnote_core/onnxruntime`.

