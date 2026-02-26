#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import { performance } from 'node:perf_hooks';
import { compareAudioFilesWelch } from '../src/audio-welch-compare.mjs';
import { createAudioToMidiConverter as createNeuralNoteConverter } from '../src/neuralnote.mjs';
import { estimateTempoFromAudioFile, shutdownTempoBpmDaemon } from '../src/tempo-bpm-onnx.mjs';
import {
  preferGlobalTempoBpmWhenConsistent,
  quantizeTempoEstimate as quantizeTempoEstimateBpm
} from '../src/tempo-quantization.mjs';

const PROJECT_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const INPUT_DIR_CANDIDATES = ['Audio/mp3', 'audio/mp3', 'audio/ogg', 'Audio/ogg'];
const AUDIO_EXTENSIONS = new Set(['.mp3', '.ogg', '.wav']);

function resolveCliFileName(baseName) {
  return process.platform === 'win32' ? `${baseName}.exe` : baseName;
}

function resolveOnnxRuntimeSubdir() {
  return process.platform === 'win32' ? 'windows-x64' : 'linux-x64';
}

const DEFAULT_TEMPO_CLI_BIN = path.join(PROJECT_ROOT, 'third_party', 'tempocnn_core', 'bin', resolveCliFileName('tempo_cnn_cli'));
const DEFAULT_TEMPO_MODEL_ONNX = path.join(PROJECT_ROOT, 'third_party', 'tempo_cnn', 'tempocnn', 'models', 'fcn.onnx');
const DEFAULT_TEMPO_ONNX_LIB_DIR = path.join(
  PROJECT_ROOT,
  'third_party',
  'onnxruntime',
  resolveOnnxRuntimeSubdir(),
  'lib'
);
const DEFAULT_NEURALNOTE_MODEL_DIR = path.join(PROJECT_ROOT, 'third_party', 'neuralnote_core', 'modeldata');
const DEFAULT_NEURALNOTE_CLI_BIN = path.join(
  PROJECT_ROOT,
  'third_party',
  'neuralnote_core',
  'bin',
  resolveCliFileName('nn_transcriber_cli')
);
const DEFAULT_NEURALNOTE_ONNX_LIB_DIR = DEFAULT_TEMPO_ONNX_LIB_DIR;

const DEFAULTS = {
  iterations: 24,
  seed: 20260225,
  maxFiles: 0,
  welchSampleRate: 22050,
  welchNperseg: 4096,
  welchOverlap: 2048,
  welchNfft: 4096,
  welchMinHz: 1,
  welchMaxHz: 3000,
  durationToleranceSeconds: 0.15,
  tempoQuantStepBpm: 10,
  tempoMinBpm: 40,
  tempoMaxBpm: 200,
  tempoDecimals: 1,
  tempoGlobalStdMultiplier: 3,
  forceMidiDuration: true,
  midiDurationToleranceSeconds: 0.01,
  syncStrategy: 'harmonic',
  syncHarmonicCount: 8,
  syncMaxLagSeconds: 2.5,
  midiToWavPython: 'python3',
  tempoBackend: 'onnx',
  tempoCliBin: DEFAULT_TEMPO_CLI_BIN,
  tempoModelOnnx: DEFAULT_TEMPO_MODEL_ONNX,
  tempoOnnxLibDir: DEFAULT_TEMPO_ONNX_LIB_DIR,
  neuralnoteModelDir: DEFAULT_NEURALNOTE_MODEL_DIR,
  neuralnoteCliBin: DEFAULT_NEURALNOTE_CLI_BIN,
  neuralnoteOnnxLibDir: DEFAULT_NEURALNOTE_ONNX_LIB_DIR
};

const BASE_PRESET = {
  noteSensitivity: 0.645,
  splitSensitivity: 0.69,
  minNoteDurationMs: 24,
  melodiaTrick: false,
  minPitchHz: 1,
  maxPitchHz: 3000,
  energyTolerance: 11
};

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function toFiniteNumber(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function parseBooleanFlag(rawValue, flagName) {
  const normalized = String(rawValue ?? '')
    .trim()
    .toLowerCase();
  if (normalized === '1' || normalized === 'true' || normalized === 'yes' || normalized === 'on') return true;
  if (normalized === '0' || normalized === 'false' || normalized === 'no' || normalized === 'off') return false;
  throw new Error(`Invalid value for ${flagName}. Use true/false (or 1/0).`);
}

function parseIntegerFlag(rawValue, flagName) {
  const parsed = Number(rawValue);
  if (!Number.isInteger(parsed)) throw new Error(`Invalid value for ${flagName}. Expected an integer.`);
  return parsed;
}

function parseNumberFlag(rawValue, flagName) {
  const parsed = Number(rawValue);
  if (!Number.isFinite(parsed)) throw new Error(`Invalid value for ${flagName}. Expected a number.`);
  return parsed;
}

function round(value, decimals = 6) {
  const scale = 10 ** Math.max(0, Math.min(9, Math.floor(decimals)));
  return Math.round(toFiniteNumber(value, 0) * scale) / scale;
}

function normalizeText(value) {
  return String(value || '').trim();
}

function sanitizeBaseName(fileName) {
  return normalizeText(fileName)
    .replace(/\.[^/.]+$/g, '')
    .replace(/[^\w.-]/g, '_')
    .replace(/_+/g, '_')
    .replace(/^\.+/, '')
    .replace(/^_+/, '')
    .replace(/[._-]+$/, '');
}

function toProjectRelative(filePath) {
  return path.relative(PROJECT_ROOT, filePath) || '.';
}

function usage() {
  return [
    'Usage: node scripts/optimize-conversion-welch.mjs --sf2 <soundfont.sf2> [options]',
    '',
    'Options:',
    '  --input-dir <dir>                 Input audio directory (mp3/ogg/wav).',
    '  --output-dir <dir>                Output directory (default: reports/welch-optimization/<timestamp>).',
    '  --sf2 <file>                      SoundFont path for MIDI->WAV rendering (required).',
    '  --iterations <int>                Number of preset candidates (default: 24).',
    '  --max-files <int>                 Limit number of input files (0 = all).',
    '  --seed <int>                      RNG seed for reproducible candidate generation.',
    '  --midi-to-wav-python <python>     Python executable for scripts/midi_to_wav.py.',
    '  --midi-to-wav-script <path>       Custom MIDI->WAV script path.',
    '  --tempo-cli-bin <path>            Tempo C++ ONNX CLI path (default: third_party/tempocnn_core/bin/tempo_cnn_cli).',
    '  --tempo-model-onnx <path>         Tempo ONNX model path (default: third_party/tempo_cnn/tempocnn/models/fcn.onnx).',
    '  --tempo-onnx-lib-dir <path>       ONNX Runtime library dir for Tempo-CNN C++.',
    '  --neuralnote-cli-bin <path>       NeuralNote C++ CLI binary path.',
    '  --neuralnote-model-dir <path>     NeuralNote model directory.',
    '  --neuralnote-onnx-lib-dir <path>  ONNX Runtime library dir for NeuralNote C++.',
    '  --tempo-backend <onnx|cpp>        Deprecated alias; only onnx/cpp is accepted.',
    '  --tempo-python <python>           Deprecated and ignored (Python backend removed in this workflow).',
    '  --tempo-model <name>              Deprecated and ignored (use --tempo-model-onnx).',
    '  --tempo-quant-step <bpm>          BPM quantization step (default: 10).',
    '  --tempo-min-bpm <bpm>             Minimum quantized BPM (default: 40).',
    '  --tempo-max-bpm <bpm>             Maximum quantized BPM (default: 200).',
    '  --tempo-decimals <int>            Decimal digits for quantized BPM (default: 1).',
    '  --tempo-global-std-multiplier <n> Use global BPM when in mean(variable) ± n*std(variable) (default: 3).',
    '  --force-midi-duration <bool>      Scale MIDI note times/durations to match source duration (default: true).',
    '  --midi-duration-tolerance-sec <s> Skip scaling if already within tolerance (default: 0.01).',
    '  --sync-strategy <none|harmonic>   Audio sync before Welch compare (default: harmonic).',
    '  --sync-harmonic-count <int>       Dominant harmonics for sync (default: 8).',
    '  --sync-max-lag-sec <s>            Max lag searched by sync correlation (default: 2.5).',
    '  --welch-sample-rate <hz>          Welch analysis sample rate (default: 22050).',
    '  --welch-nperseg <samples>         Welch segment length (default: 4096).',
    '  --welch-overlap <samples>         Welch overlap (default: 2048).',
    '  --welch-nfft <samples>            Welch FFT size (default: 4096).',
    '  --welch-min-hz <hz>               Lower frequency bound (default: 1).',
    '  --welch-max-hz <hz>               Upper frequency bound (default: 3000).',
    '  --duration-tolerance-sec <sec>    Allowed duration mismatch before penalty (default: 0.15).',
    '  --keep-failed-artifacts <bool>    Keep MIDI/WAV on candidate failure (default: false).'
  ].join('\n');
}

function parseArgs(argv) {
  const args = {
    ...DEFAULTS,
    keepFailedArtifacts: false
  };

  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const next = argv[i + 1];
    if (token === '--input-dir' && next) {
      args.inputDir = String(next);
      i += 1;
    } else if (token === '--output-dir' && next) {
      args.outputDir = String(next);
      i += 1;
    } else if (token === '--sf2' && next) {
      args.sf2 = String(next);
      i += 1;
    } else if (token === '--iterations' && next) {
      args.iterations = parseIntegerFlag(next, '--iterations');
      i += 1;
    } else if (token === '--max-files' && next) {
      args.maxFiles = parseIntegerFlag(next, '--max-files');
      i += 1;
    } else if (token === '--seed' && next) {
      args.seed = parseIntegerFlag(next, '--seed');
      i += 1;
    } else if (token === '--midi-to-wav-python' && next) {
      args.midiToWavPython = String(next);
      i += 1;
    } else if (token === '--midi-to-wav-script' && next) {
      args.midiToWavScript = String(next);
      i += 1;
    } else if (token === '--tempo-backend' && next) {
      args.tempoBackend = String(next);
      i += 1;
    } else if (token === '--tempo-python' && next) {
      args.tempoPython = String(next);
      i += 1;
    } else if (token === '--tempo-cli-bin' && next) {
      args.tempoCliBin = String(next);
      i += 1;
    } else if (token === '--tempo-model-onnx' && next) {
      args.tempoModelOnnx = String(next);
      i += 1;
    } else if (token === '--tempo-onnx-lib-dir' && next) {
      args.tempoOnnxLibDir = String(next);
      i += 1;
    } else if (token === '--neuralnote-cli-bin' && next) {
      args.neuralnoteCliBin = String(next);
      i += 1;
    } else if (token === '--neuralnote-model-dir' && next) {
      args.neuralnoteModelDir = String(next);
      i += 1;
    } else if (token === '--neuralnote-onnx-lib-dir' && next) {
      args.neuralnoteOnnxLibDir = String(next);
      i += 1;
    } else if (token === '--tempo-model' && next) {
      args.tempoModel = String(next);
      i += 1;
    } else if (token === '--tempo-quant-step' && next) {
      args.tempoQuantStepBpm = parseNumberFlag(next, '--tempo-quant-step');
      i += 1;
    } else if (token === '--tempo-min-bpm' && next) {
      args.tempoMinBpm = parseNumberFlag(next, '--tempo-min-bpm');
      i += 1;
    } else if (token === '--tempo-max-bpm' && next) {
      args.tempoMaxBpm = parseNumberFlag(next, '--tempo-max-bpm');
      i += 1;
    } else if (token === '--tempo-decimals' && next) {
      args.tempoDecimals = parseIntegerFlag(next, '--tempo-decimals');
      i += 1;
    } else if (token === '--tempo-global-std-multiplier' && next) {
      args.tempoGlobalStdMultiplier = parseNumberFlag(next, '--tempo-global-std-multiplier');
      i += 1;
    } else if (token === '--force-midi-duration' && next) {
      args.forceMidiDuration = parseBooleanFlag(next, '--force-midi-duration');
      i += 1;
    } else if (token === '--midi-duration-tolerance-sec' && next) {
      args.midiDurationToleranceSeconds = parseNumberFlag(next, '--midi-duration-tolerance-sec');
      i += 1;
    } else if (token === '--sync-strategy' && next) {
      args.syncStrategy = String(next).trim().toLowerCase();
      i += 1;
    } else if (token === '--sync-harmonic-count' && next) {
      args.syncHarmonicCount = parseIntegerFlag(next, '--sync-harmonic-count');
      i += 1;
    } else if (token === '--sync-max-lag-sec' && next) {
      args.syncMaxLagSeconds = parseNumberFlag(next, '--sync-max-lag-sec');
      i += 1;
    } else if (token === '--welch-sample-rate' && next) {
      args.welchSampleRate = parseIntegerFlag(next, '--welch-sample-rate');
      i += 1;
    } else if (token === '--welch-nperseg' && next) {
      args.welchNperseg = parseIntegerFlag(next, '--welch-nperseg');
      i += 1;
    } else if (token === '--welch-overlap' && next) {
      args.welchOverlap = parseIntegerFlag(next, '--welch-overlap');
      i += 1;
    } else if (token === '--welch-nfft' && next) {
      args.welchNfft = parseIntegerFlag(next, '--welch-nfft');
      i += 1;
    } else if (token === '--welch-min-hz' && next) {
      args.welchMinHz = parseNumberFlag(next, '--welch-min-hz');
      i += 1;
    } else if (token === '--welch-max-hz' && next) {
      args.welchMaxHz = parseNumberFlag(next, '--welch-max-hz');
      i += 1;
    } else if (token === '--duration-tolerance-sec' && next) {
      args.durationToleranceSeconds = parseNumberFlag(next, '--duration-tolerance-sec');
      i += 1;
    } else if (token === '--keep-failed-artifacts' && next) {
      args.keepFailedArtifacts = parseBooleanFlag(next, '--keep-failed-artifacts');
      i += 1;
    } else if (token === '--help' || token === '-h') {
      args.help = true;
    } else {
      throw new Error(`Unknown argument: ${token}`);
    }
  }

  return args;
}

function validateArgs(args) {
  if (args.help) return;
  if (!normalizeText(args.sf2)) {
    throw new Error('Missing required --sf2 argument.');
  }
  if (args.iterations <= 0) {
    throw new Error('--iterations must be > 0.');
  }
  if (args.welchSampleRate <= 0 || args.welchNperseg <= 0 || args.welchNfft <= 0 || args.welchOverlap < 0) {
    throw new Error('Welch parameters must be positive, overlap must be >= 0.');
  }
  if (args.welchMaxHz <= args.welchMinHz) {
    throw new Error('--welch-max-hz must be greater than --welch-min-hz.');
  }
  if (args.tempoMaxBpm <= args.tempoMinBpm) {
    throw new Error('--tempo-max-bpm must be greater than --tempo-min-bpm.');
  }
  if (args.tempoQuantStepBpm <= 0) {
    throw new Error('--tempo-quant-step must be > 0.');
  }
  if (args.midiDurationToleranceSeconds < 0) {
    throw new Error('--midi-duration-tolerance-sec must be >= 0.');
  }
  if (args.syncStrategy !== 'none' && args.syncStrategy !== 'harmonic') {
    throw new Error('--sync-strategy must be "none" or "harmonic".');
  }
  if (args.syncHarmonicCount <= 0) {
    throw new Error('--sync-harmonic-count must be > 0.');
  }
  if (args.syncMaxLagSeconds < 0) {
    throw new Error('--sync-max-lag-sec must be >= 0.');
  }
  const backend = normalizeText(args.tempoBackend).toLowerCase();
  if (backend && backend !== 'onnx' && backend !== 'cpp') {
    throw new Error('This workflow supports only ONNX/C++ tempo estimation. Use --tempo-backend onnx.');
  }
}

async function isDirectory(directoryPath) {
  try {
    const stats = await fs.stat(directoryPath);
    return stats.isDirectory();
  } catch {
    return false;
  }
}

async function findInputDirectory(explicitPath) {
  if (explicitPath) {
    const resolved = path.resolve(explicitPath);
    if (!(await isDirectory(resolved))) {
      throw new Error(`Input directory not found: ${resolved}`);
    }
    return resolved;
  }

  for (const candidate of INPUT_DIR_CANDIDATES) {
    const candidatePath = path.resolve(PROJECT_ROOT, candidate);
    if (await isDirectory(candidatePath)) return candidatePath;
  }

  throw new Error(
    `No input directory found. Checked: ${INPUT_DIR_CANDIDATES.map((entry) => path.resolve(PROJECT_ROOT, entry)).join(', ')}`
  );
}

async function collectAudioFiles(inputDir, maxFiles = 0) {
  const entries = await fs.readdir(inputDir, { withFileTypes: true });
  const files = entries
    .filter((entry) => entry.isFile() && AUDIO_EXTENSIONS.has(path.extname(entry.name).toLowerCase()))
    .map((entry) => path.join(inputDir, entry.name))
    .sort((left, right) => left.localeCompare(right));
  if (maxFiles > 0) return files.slice(0, maxFiles);
  return files;
}

let cachedAudioDecode = null;
async function getAudioDecode() {
  if (cachedAudioDecode) return cachedAudioDecode;
  const moduleValue = await import('audio-decode');
  const decodeAudio = moduleValue?.default;
  if (typeof decodeAudio !== 'function') {
    throw new Error('audio-decode dependency is not available.');
  }
  cachedAudioDecode = decodeAudio;
  return decodeAudio;
}

let cachedMidiClass = null;
async function getMidiClass() {
  if (cachedMidiClass) return cachedMidiClass;
  const moduleValue = await import('@tonejs/midi');
  const toneMidiExports =
    moduleValue?.default && typeof moduleValue.default === 'object' ? moduleValue.default : moduleValue;
  const Midi = toneMidiExports?.Midi;
  if (typeof Midi !== 'function') {
    throw new Error('@tonejs/midi dependency is not available.');
  }
  cachedMidiClass = Midi;
  return Midi;
}

async function decodeAudioDurationSecondsFromBuffer(buffer) {
  const decodeAudio = await getAudioDecode();
  const decoded = await decodeAudio(Buffer.from(buffer));
  const sampleRate = Math.max(1, toFiniteNumber(decoded?.sampleRate, DEFAULTS.welchSampleRate));
  const sampleCount = Math.max(0, Number(decoded?.length) || 0);
  return sampleCount / sampleRate;
}

function extractMidiDurationSeconds(midi) {
  let maxEnd = 0;
  for (const track of midi.tracks || []) {
    for (const note of track.notes || []) {
      const time = Math.max(0, toFiniteNumber(note.time, 0));
      const duration = Math.max(0, toFiniteNumber(note.duration, 0));
      maxEnd = Math.max(maxEnd, time + duration);
    }
  }
  return maxEnd;
}

async function normalizeMidiDurationBuffer(midiBuffer, targetDurationSeconds, options = {}) {
  const Midi = await getMidiClass();
  const midi = new Midi(midiBuffer);
  const currentDurationSeconds = extractMidiDurationSeconds(midi);
  const target = Math.max(0, toFiniteNumber(targetDurationSeconds, 0));
  const tolerance = Math.max(0, toFiniteNumber(options.toleranceSeconds, 0.01));

  if (target <= 0 || currentDurationSeconds <= 0) {
    return {
      applied: false,
      scale: 1,
      currentDurationSeconds,
      targetDurationSeconds: target,
      normalizedDurationSeconds: currentDurationSeconds,
      midiBuffer
    };
  }

  const deltaSeconds = target - currentDurationSeconds;
  if (Math.abs(deltaSeconds) <= tolerance) {
    return {
      applied: false,
      scale: 1,
      currentDurationSeconds,
      targetDurationSeconds: target,
      normalizedDurationSeconds: currentDurationSeconds,
      midiBuffer
    };
  }

  const rawScale = target / currentDurationSeconds;
  const scale = clamp(rawScale, 0.2, 5);
  for (const track of midi.tracks || []) {
    for (const note of track.notes || []) {
      note.time = Math.max(0, toFiniteNumber(note.time, 0) * scale);
      note.duration = Math.max(0.001, toFiniteNumber(note.duration, 0.001) * scale);
    }
    for (const pitchBend of track.pitchBends || []) {
      pitchBend.time = Math.max(0, toFiniteNumber(pitchBend.time, 0) * scale);
    }
    const controlChanges = track.controlChanges || {};
    for (const key of Object.keys(controlChanges)) {
      const ccEvents = Array.isArray(controlChanges[key]) ? controlChanges[key] : [];
      for (const cc of ccEvents) {
        cc.time = Math.max(0, toFiniteNumber(cc.time, 0) * scale);
      }
    }
  }

  const midiBytes = midi.toArray();
  const normalizedBuffer = Buffer.from(midiBytes.buffer, midiBytes.byteOffset, midiBytes.byteLength);
  const normalizedDurationSeconds = extractMidiDurationSeconds(midi);
  return {
    applied: true,
    scale,
    currentDurationSeconds,
    targetDurationSeconds: target,
    normalizedDurationSeconds,
    midiBuffer: normalizedBuffer
  };
}

function mulberry32(seed) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let x = Math.imul(t ^ (t >>> 15), 1 | t);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function randomBetween(rng, min, max) {
  return min + (max - min) * rng();
}

function randomIntBetween(rng, min, max) {
  return Math.floor(randomBetween(rng, min, max + 1));
}

function buildPresetKey(preset) {
  return JSON.stringify({
    noteSensitivity: round(preset.noteSensitivity, 3),
    splitSensitivity: round(preset.splitSensitivity, 3),
    minNoteDurationMs: Math.round(toFiniteNumber(preset.minNoteDurationMs, 24)),
    melodiaTrick: Boolean(preset.melodiaTrick),
    minPitchHz: round(preset.minPitchHz, 3),
    maxPitchHz: round(preset.maxPitchHz, 3),
    energyTolerance: Math.round(toFiniteNumber(preset.energyTolerance, 11))
  });
}

function normalizePreset(preset = {}) {
  return {
    noteSensitivity: round(clamp(toFiniteNumber(preset.noteSensitivity, BASE_PRESET.noteSensitivity), 0, 1), 3),
    splitSensitivity: round(clamp(toFiniteNumber(preset.splitSensitivity, BASE_PRESET.splitSensitivity), 0, 1), 3),
    minNoteDurationMs: Math.round(clamp(toFiniteNumber(preset.minNoteDurationMs, BASE_PRESET.minNoteDurationMs), 8, 120)),
    melodiaTrick: Boolean(preset.melodiaTrick),
    minPitchHz: Math.round(clamp(toFiniteNumber(preset.minPitchHz, BASE_PRESET.minPitchHz), 1, 3000)),
    maxPitchHz: 3000,
    energyTolerance: Math.round(clamp(toFiniteNumber(preset.energyTolerance, BASE_PRESET.energyTolerance), 1, 32))
  };
}

function buildRandomPreset(rng) {
  return normalizePreset({
    noteSensitivity: randomBetween(rng, 0.5, 0.9),
    splitSensitivity: randomBetween(rng, 0.5, 0.88),
    minNoteDurationMs: randomIntBetween(rng, 8, 60),
    melodiaTrick: rng() >= 0.65,
    minPitchHz: randomIntBetween(rng, 1, 80),
    maxPitchHz: 3000,
    energyTolerance: randomIntBetween(rng, 6, 18)
  });
}

function mutatePresetAround(rng, sourcePreset, intensity = 1) {
  const safeIntensity = clamp(toFiniteNumber(intensity, 1), 0.05, 2);
  const preset = normalizePreset(sourcePreset);
  const durationDelta = Math.max(3, Math.round(20 * safeIntensity));
  const pitchDelta = Math.max(5, Math.round(30 * safeIntensity));
  const energyDelta = Math.max(1, Math.round(6 * safeIntensity));
  const sensitivityDelta = 0.18 * safeIntensity;

  return normalizePreset({
    noteSensitivity: preset.noteSensitivity + randomBetween(rng, -sensitivityDelta, sensitivityDelta),
    splitSensitivity: preset.splitSensitivity + randomBetween(rng, -sensitivityDelta, sensitivityDelta),
    minNoteDurationMs: preset.minNoteDurationMs + randomIntBetween(rng, -durationDelta, durationDelta),
    melodiaTrick: rng() < 0.18 * safeIntensity ? !preset.melodiaTrick : preset.melodiaTrick,
    minPitchHz: preset.minPitchHz + randomIntBetween(rng, -pitchDelta, pitchDelta),
    maxPitchHz: 3000,
    energyTolerance: preset.energyTolerance + randomIntBetween(rng, -energyDelta, energyDelta)
  });
}

function buildOptimizationPlan(iterations) {
  const totalIterations = Math.max(1, Math.round(toFiniteNumber(iterations, DEFAULTS.iterations)));
  const coarseIterations =
    totalIterations <= 4 ? totalIterations : Math.max(4, Math.round(totalIterations * 0.65));
  const refineIterations = Math.max(0, totalIterations - coarseIterations);
  const refineSeedCount =
    refineIterations > 0
      ? Math.max(1, Math.min(coarseIterations, Math.round(Math.max(2, Math.min(8, coarseIterations * 0.25)))))
      : 0;
  return {
    totalIterations,
    coarseIterations,
    refineIterations,
    refineSeedCount
  };
}

function createCandidateSampler(seed) {
  const rng = mulberry32(seed);
  const seen = new Set();
  let nextId = 0;

  const pushPreset = (preset, phase) => {
    const normalizedPreset = normalizePreset(preset);
    const key = buildPresetKey(normalizedPreset);
    if (seen.has(key)) return false;
    seen.add(key);
    return {
      id: nextId++,
      key,
      phase,
      preset: normalizedPreset
    };
  };

  const pushRandomPreset = (phase) => {
    for (let attempt = 0; attempt < 256; attempt += 1) {
      const candidate = pushPreset(buildRandomPreset(rng), phase);
      if (candidate) return candidate;
    }
    return null;
  };

  const pushMutatedPreset = (basePreset, phase, intensity = 1) => {
    for (let attempt = 0; attempt < 256; attempt += 1) {
      const mutated = mutatePresetAround(rng, basePreset, intensity);
      const candidate = pushPreset(mutated, phase);
      if (candidate) return candidate;
    }
    return null;
  };

  return {
    pushPreset,
    pushRandomPreset,
    pushMutatedPreset
  };
}

function buildCoarseCandidates(plan, sampler) {
  const candidates = [];
  const push = (preset) => {
    const candidate = sampler.pushPreset(preset, 'coarse');
    if (candidate) candidates.push(candidate);
  };

  push({ ...BASE_PRESET });
  push({ ...BASE_PRESET, melodiaTrick: true });
  push({ ...BASE_PRESET, minNoteDurationMs: 16, energyTolerance: 9 });

  while (candidates.length < plan.coarseIterations) {
    const candidate = sampler.pushRandomPreset('coarse');
    if (!candidate) break;
    candidates.push(candidate);
  }

  return candidates.slice(0, plan.coarseIterations);
}

function buildRefineCandidates(plan, sampler, rankedResults = []) {
  if (plan.refineIterations <= 0) return [];

  const candidates = [];
  const seedPresets = rankedResults.slice(0, plan.refineSeedCount).map((entry) => entry.preset);
  const fallbackPreset = seedPresets[0] || BASE_PRESET;

  let loop = 0;
  while (candidates.length < plan.refineIterations && loop < plan.refineIterations * 128) {
    const basePreset = seedPresets[loop % Math.max(1, seedPresets.length)] || fallbackPreset;
    const intensity = loop % 3 === 0 ? 0.85 : loop % 3 === 1 ? 0.55 : 0.35;
    const candidate = sampler.pushMutatedPreset(basePreset, 'refine', intensity);
    if (candidate) candidates.push(candidate);
    loop += 1;
  }

  while (candidates.length < plan.refineIterations) {
    const candidate = sampler.pushRandomPreset('refine');
    if (!candidate) break;
    candidates.push(candidate);
  }

  return candidates.slice(0, plan.refineIterations);
}

function runCommand(command, args, options = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd: options.cwd || process.cwd(),
      env: options.env || process.env
    });
    let stdout = '';
    let stderr = '';

    child.stdout.on('data', (chunk) => {
      stdout += String(chunk);
    });
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });
    child.on('error', (error) => {
      reject(new Error(`Failed to start "${command}": ${error.message}`));
    });
    child.on('close', (code, signal) => {
      if (code === 0) {
        resolve({ stdout, stderr });
        return;
      }
      const details = stderr.trim() || stdout.trim() || `exit code ${code}${signal ? ` (${signal})` : ''}`;
      reject(new Error(`Command failed (${command}): ${details}`));
    });
  });
}

async function renderMidiToWav({
  pythonBin,
  scriptPath,
  midiPath,
  wavPath,
  sf2Path,
  sampleRate
}) {
  const commandArgs = [
    scriptPath,
    '--input',
    midiPath,
    '--output',
    wavPath,
    '--sf2',
    sf2Path,
    '--sample-rate',
    `${sampleRate}`
  ];
  await runCommand(pythonBin, commandArgs);
}

function computeTrackObjective(comparisonMetrics, durationToleranceSeconds) {
  const cosinePenalty = (1 - clamp(toFiniteNumber(comparisonMetrics.cosineSimilarity, 0), -1, 1)) * 12;
  const rmsePenalty = toFiniteNumber(comparisonMetrics.rmseDb, 0);
  const maePenalty = toFiniteNumber(comparisonMetrics.maeDb, 0) * 0.35;
  const convergencePenalty = toFiniteNumber(comparisonMetrics.spectralConvergence, 0) * 3;
  const spectralPenalty = rmsePenalty + maePenalty + cosinePenalty + convergencePenalty;

  const durationMismatchSeconds = Math.abs(toFiniteNumber(comparisonMetrics.durationMismatchSeconds, 0));
  const tolerance = Math.max(0.001, toFiniteNumber(durationToleranceSeconds, 0.15));
  const durationPenalty =
    durationMismatchSeconds <= tolerance
      ? 0
      : 100 + ((durationMismatchSeconds - tolerance) / tolerance) * 25;

  return {
    objective: spectralPenalty + durationPenalty,
    spectralPenalty,
    durationPenalty
  };
}

async function ensureFileExists(filePath, label) {
  try {
    await fs.access(filePath);
  } catch {
    throw new Error(`${label} not found: ${filePath}`);
  }
}

async function estimateAndQuantizeTempoMap(inputPath, args) {
  const rawEstimate = await estimateTempoFromAudioFile(inputPath, {
    tempoCliBin: path.resolve(args.tempoCliBin),
    tempoModelOnnxPath: path.resolve(args.tempoModelOnnx),
    onnxLibDir: path.resolve(args.tempoOnnxLibDir),
    interpolate: true,
    localTempo: true
  });
  const consistencyDecision = preferGlobalTempoBpmWhenConsistent(rawEstimate, {
    stdMultiplier: args.tempoGlobalStdMultiplier,
    minVariablePoints: 3
  });
  const quantized = quantizeTempoEstimateBpm(consistencyDecision.selectedEstimate, {
    stepBpm: args.tempoQuantStepBpm,
    minBpm: args.tempoMinBpm,
    maxBpm: args.tempoMaxBpm,
    decimals: args.tempoDecimals
  });
  return {
    raw: rawEstimate,
    consistency: consistencyDecision,
    quantized
  };
}

async function loadTrackContexts(inputFiles, args) {
  const contexts = [];
  for (let i = 0; i < inputFiles.length; i += 1) {
    const inputPath = inputFiles[i];
    const buffer = await fs.readFile(inputPath);
    const inputDurationSeconds = await decodeAudioDurationSecondsFromBuffer(buffer);
    const ext = path.extname(inputPath).toLowerCase();
    process.stdout.write(`[tempo ${i + 1}/${inputFiles.length}] ${toProjectRelative(inputPath)}\n`);
    const tempo = await estimateAndQuantizeTempoMap(inputPath, args);
    const consistency = tempo.consistency;
    process.stdout.write(
      `  raw=${round(tempo.raw.bpm, 3)} quantized=${round(tempo.quantized.bpm, 3)} `
        + `strategy=${consistency.strategy} `
        + `varMean=${round(consistency.stats.variableMeanBpm, 3)} `
        + `varStd=${round(consistency.stats.variableStdBpm, 3)} `
        + `duration=${round(inputDurationSeconds, 3)}s\n`
    );
    contexts.push({
      id: i,
      inputPath,
      inputLabel: toProjectRelative(inputPath),
      ext,
      sourceBuffer: buffer,
      inputDurationSeconds,
      tempo
    });
  }
  return contexts;
}

async function evaluateCandidate(candidate, trackContexts, converter, runDir, args, sf2Path, midiToWavScriptPath) {
  const candidateDir = path.join(runDir, 'candidates', `candidate_${String(candidate.id).padStart(3, '0')}`);
  await fs.mkdir(candidateDir, { recursive: true });
  const startedAt = performance.now();
  const perTrack = [];

  for (const track of trackContexts) {
    const baseName = sanitizeBaseName(path.basename(track.inputPath)) || `track_${track.id + 1}`;
    const midiPath = path.join(candidateDir, `${baseName}.mid`);
    const renderedWavPath = path.join(candidateDir, `${baseName}.render.wav`);

    const row = {
      trackId: track.id,
      inputPath: track.inputPath,
      midiPath,
      renderedWavPath,
      sourceDurationSeconds: round(track.inputDurationSeconds, 6),
      tempo: {
        rawBpm: round(track.tempo.raw.bpm, 6),
        quantizedBpm: round(track.tempo.quantized.bpm, 6),
        strategy: track.tempo.consistency.strategy,
        rawTempoPoints: Array.isArray(track.tempo.raw.tempoMap) ? track.tempo.raw.tempoMap.length : 0,
        quantizedTempoPoints: Array.isArray(track.tempo.quantized.tempoMap) ? track.tempo.quantized.tempoMap.length : 0,
        variableMeanBpm: round(track.tempo.consistency.stats.variableMeanBpm, 6),
        variableStdBpm: round(track.tempo.consistency.stats.variableStdBpm, 6),
        globalCheckLowerBoundBpm: round(track.tempo.consistency.stats.lowerBound, 6),
        globalCheckUpperBoundBpm: round(track.tempo.consistency.stats.upperBound, 6)
      }
    };

    try {
      const conversionStart = performance.now();
      const rawMidiBuffer = await converter.convertAudioBufferToMidiBuffer(track.sourceBuffer, track.ext, {
        conversionPreset: 'balanced',
        neuralnotePreset: candidate.preset,
        tempoBpm: track.tempo.quantized.bpm,
        tempoMap: track.tempo.quantized.tempoMap
      });
      row.conversionSeconds = round((performance.now() - conversionStart) / 1000, 3);

      let midiBuffer = rawMidiBuffer;
      if (args.forceMidiDuration) {
        const durationNormalization = await normalizeMidiDurationBuffer(rawMidiBuffer, track.inputDurationSeconds, {
          toleranceSeconds: args.midiDurationToleranceSeconds
        });
        midiBuffer = durationNormalization.midiBuffer;
        row.durationNormalization = {
          applied: durationNormalization.applied,
          scale: round(durationNormalization.scale, 9),
          sourceMidiDurationSeconds: round(durationNormalization.currentDurationSeconds, 6),
          targetDurationSeconds: round(durationNormalization.targetDurationSeconds, 6),
          normalizedDurationSeconds: round(durationNormalization.normalizedDurationSeconds, 6)
        };
      }

      await fs.writeFile(midiPath, midiBuffer);

      const renderStart = performance.now();
      await renderMidiToWav({
        pythonBin: args.midiToWavPython,
        scriptPath: midiToWavScriptPath,
        midiPath,
        wavPath: renderedWavPath,
        sf2Path,
        sampleRate: args.welchSampleRate
      });
      row.renderSeconds = round((performance.now() - renderStart) / 1000, 3);

      const comparison = await compareAudioFilesWelch(
        {
          referenceAudioPath: track.inputPath,
          renderedAudioPath: renderedWavPath
        },
        {
          sampleRate: args.welchSampleRate,
          nperseg: args.welchNperseg,
          noverlap: args.welchOverlap,
          nfft: args.welchNfft,
          minFrequencyHz: args.welchMinHz,
          maxFrequencyHz: args.welchMaxHz,
          durationToleranceSeconds: args.durationToleranceSeconds,
          forceDurationSeconds: track.inputDurationSeconds,
          requireDurationMatch: true,
          alignDuration: 'trim',
          trimSilenceForDuration: false,
          syncStrategy: args.syncStrategy,
          syncHarmonicCount: args.syncHarmonicCount,
          syncMaxLagSeconds: args.syncMaxLagSeconds,
          includeSpectra: false
        }
      );

      const objective = computeTrackObjective(comparison.metrics, args.durationToleranceSeconds);
      row.metrics = {
        objective: round(objective.objective, 6),
        spectralPenalty: round(objective.spectralPenalty, 6),
        durationPenalty: round(objective.durationPenalty, 6),
        cosineSimilarity: round(comparison.metrics.cosineSimilarity, 6),
        rmseDb: round(comparison.metrics.rmseDb, 6),
        maeDb: round(comparison.metrics.maeDb, 6),
        spectralConvergence: round(comparison.metrics.spectralConvergence, 6),
        durationMismatchSeconds: round(comparison.metrics.durationMismatchSeconds, 6),
        durationRatio: round(comparison.metrics.durationRatio, 6),
        durationMatch: Boolean(comparison.metrics.durationMatch),
        dominantFrequencyDeltaHz: round(comparison.metrics.dominantFrequencyDeltaHz, 6),
        syncStrategy: String(comparison.metrics.syncStrategy || 'none'),
        syncLagSeconds: round(comparison.metrics.syncLagSeconds, 6),
        syncLagSamples: Math.round(toFiniteNumber(comparison.metrics.syncLagSamples, 0)),
        syncScore: round(comparison.metrics.syncScore, 6)
      };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      row.error = message;
      row.metrics = {
        objective: 1e9,
        spectralPenalty: 1e9,
        durationPenalty: 0
      };
      if (!args.keepFailedArtifacts) {
        await fs.rm(midiPath, { force: true }).catch(() => undefined);
        await fs.rm(renderedWavPath, { force: true }).catch(() => undefined);
      }
    }

    perTrack.push(row);
  }

  const totals = perTrack.reduce(
    (acc, row) => {
      const metrics = row.metrics || {};
      acc.objective += toFiniteNumber(metrics.objective, 1e9);
      acc.spectral += toFiniteNumber(metrics.spectralPenalty, 1e9);
      acc.duration += toFiniteNumber(metrics.durationPenalty, 0);
      acc.durationMismatch += toFiniteNumber(metrics.durationMismatchSeconds, 0);
      acc.rmseDb += toFiniteNumber(metrics.rmseDb, 0);
      acc.cosine += toFiniteNumber(metrics.cosineSimilarity, 0);
      acc.failures += row.error ? 1 : 0;
      return acc;
    },
    {
      objective: 0,
      spectral: 0,
      duration: 0,
      durationMismatch: 0,
      rmseDb: 0,
      cosine: 0,
      failures: 0
    }
  );

  const count = Math.max(1, perTrack.length);
  return {
    id: candidate.id,
    key: candidate.key,
    phase: candidate.phase || 'coarse',
    preset: candidate.preset,
    elapsedSeconds: round((performance.now() - startedAt) / 1000, 3),
    aggregate: {
      objective: round(totals.objective / count, 6),
      spectralPenalty: round(totals.spectral / count, 6),
      durationPenalty: round(totals.duration / count, 6),
      durationMismatchSeconds: round(totals.durationMismatch / count, 6),
      rmseDb: round(totals.rmseDb / count, 6),
      cosineSimilarity: round(totals.cosine / count, 6),
      failures: totals.failures
    },
    tracks: perTrack
  };
}

function buildBestPresetCliArgs(preset) {
  return [
    '--nn-note-sensitivity',
    `${preset.noteSensitivity}`,
    '--nn-split-sensitivity',
    `${preset.splitSensitivity}`,
    '--nn-min-note-ms',
    `${preset.minNoteDurationMs}`,
    '--nn-melodia-trick',
    preset.melodiaTrick ? 'true' : 'false',
    '--nn-min-pitch-hz',
    `${preset.minPitchHz}`,
    '--nn-max-pitch-hz',
    `${preset.maxPitchHz}`,
    '--nn-energy-tolerance',
    `${preset.energyTolerance}`
  ].join(' ');
}

function emitDeprecationWarnings(args) {
  if (normalizeText(args.tempoPython)) {
    process.stdout.write('[warn] --tempo-python is ignored in this ONNX-only workflow.\n');
  }
  if (normalizeText(args.tempoModel)) {
    process.stdout.write('[warn] --tempo-model is ignored; use --tempo-model-onnx.\n');
  }
}

function resolveRuntimePaths(args) {
  return {
    tempoCliBin: path.resolve(normalizeText(args.tempoCliBin) || DEFAULT_TEMPO_CLI_BIN),
    tempoModelOnnx: path.resolve(normalizeText(args.tempoModelOnnx) || DEFAULT_TEMPO_MODEL_ONNX),
    tempoOnnxLibDir: path.resolve(normalizeText(args.tempoOnnxLibDir) || DEFAULT_TEMPO_ONNX_LIB_DIR),
    neuralnoteModelDir: path.resolve(normalizeText(args.neuralnoteModelDir) || DEFAULT_NEURALNOTE_MODEL_DIR),
    neuralnoteCliBin: path.resolve(normalizeText(args.neuralnoteCliBin) || DEFAULT_NEURALNOTE_CLI_BIN),
    neuralnoteOnnxLibDir: path.resolve(normalizeText(args.neuralnoteOnnxLibDir) || DEFAULT_NEURALNOTE_ONNX_LIB_DIR)
  };
}

async function evaluateCandidateBatch({
  label,
  candidates,
  offset,
  total,
  trackContexts,
  converter,
  runDir,
  args,
  sf2Path,
  midiToWavScriptPath
}) {
  const results = [];
  for (let index = 0; index < candidates.length; index += 1) {
    const candidate = candidates[index];
    process.stdout.write(
      `\n[${label} ${index + 1}/${candidates.length}] global ${offset + index + 1}/${total} ${candidate.key}\n`
    );
    const result = await evaluateCandidate(
      candidate,
      trackContexts,
      converter,
      runDir,
      args,
      sf2Path,
      midiToWavScriptPath
    );
    results.push(result);
    process.stdout.write(
      `  phase=${result.phase} objective=${result.aggregate.objective} rmse_db=${result.aggregate.rmseDb} `
        + `cosine=${result.aggregate.cosineSimilarity} duration_mismatch=${result.aggregate.durationMismatchSeconds}s `
        + `failures=${result.aggregate.failures}\n`
    );
  }
  return results;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    process.stdout.write(`${usage()}\n`);
    return;
  }
  validateArgs(args);
  emitDeprecationWarnings(args);

  const runtimePaths = resolveRuntimePaths(args);
  args.tempoCliBin = runtimePaths.tempoCliBin;
  args.tempoModelOnnx = runtimePaths.tempoModelOnnx;
  args.tempoOnnxLibDir = runtimePaths.tempoOnnxLibDir;
  args.neuralnoteModelDir = runtimePaths.neuralnoteModelDir;
  args.neuralnoteCliBin = runtimePaths.neuralnoteCliBin;
  args.neuralnoteOnnxLibDir = runtimePaths.neuralnoteOnnxLibDir;

  const inputDir = await findInputDirectory(args.inputDir);
  const inputFiles = await collectAudioFiles(inputDir, args.maxFiles);
  if (inputFiles.length === 0) {
    process.stdout.write(`No audio files found in ${inputDir}\n`);
    return;
  }

  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const runDir = args.outputDir
    ? path.resolve(args.outputDir)
    : path.resolve(PROJECT_ROOT, 'reports', 'welch-optimization', timestamp);
  const sf2Path = path.resolve(args.sf2);
  const midiToWavScriptPath = args.midiToWavScript
    ? path.resolve(args.midiToWavScript)
    : path.resolve(PROJECT_ROOT, 'scripts/midi_to_wav.py');
  const optimizationPlan = buildOptimizationPlan(args.iterations);

  await ensureFileExists(sf2Path, 'SoundFont');
  await ensureFileExists(midiToWavScriptPath, 'MIDI->WAV script');
  await ensureFileExists(runtimePaths.tempoCliBin, 'Tempo-CNN C++ CLI');
  await ensureFileExists(runtimePaths.tempoModelOnnx, 'Tempo-CNN ONNX model');
  await ensureFileExists(runtimePaths.tempoOnnxLibDir, 'Tempo-CNN ONNX runtime directory');
  await ensureFileExists(runtimePaths.neuralnoteCliBin, 'NeuralNote C++ CLI');
  await ensureFileExists(runtimePaths.neuralnoteModelDir, 'NeuralNote model directory');
  await ensureFileExists(runtimePaths.neuralnoteOnnxLibDir, 'NeuralNote ONNX runtime directory');
  await fs.mkdir(runDir, { recursive: true });
  await fs.mkdir(path.join(runDir, 'candidates'), { recursive: true });

  process.stdout.write(`Input directory: ${inputDir}\n`);
  process.stdout.write(`Tracks: ${inputFiles.length}\n`);
  process.stdout.write(`Run directory: ${runDir}\n`);
  process.stdout.write(`Tempo estimator: ONNX/C++ (${toProjectRelative(runtimePaths.tempoCliBin)})\n`);
  process.stdout.write(`MIDI converter: NeuralNote ONNX/C++ (${toProjectRelative(runtimePaths.neuralnoteCliBin)})\n`);
  process.stdout.write(
    `Tempo quantization: step=${args.tempoQuantStepBpm} min=${args.tempoMinBpm} max=${args.tempoMaxBpm} decimals=${args.tempoDecimals}\n`
  );
  process.stdout.write(
    `MIDI duration normalization: enabled=${args.forceMidiDuration} tolerance=${args.midiDurationToleranceSeconds}s\n`
  );
  process.stdout.write(
    `Sync strategy: ${args.syncStrategy} (harmonics=${args.syncHarmonicCount}, maxLag=${args.syncMaxLagSeconds}s)\n`
  );
  process.stdout.write(
    `Welch range: ${args.welchMinHz}-${args.welchMaxHz} Hz (duration tolerance ${args.durationToleranceSeconds}s)\n`
  );
  process.stdout.write(
    `Optimization plan: coarse=${optimizationPlan.coarseIterations}, refine=${optimizationPlan.refineIterations}, refineSeeds=${optimizationPlan.refineSeedCount}\n`
  );

  const converter = createNeuralNoteConverter({
    modelDir: runtimePaths.neuralnoteModelDir,
    modelDirLabel: toProjectRelative(runtimePaths.neuralnoteModelDir),
    cliBinaryPath: runtimePaths.neuralnoteCliBin,
    onnxLibDir: runtimePaths.neuralnoteOnnxLibDir
  });
  await converter.assertModelReady();

  const trackContexts = await loadTrackContexts(inputFiles, args);
  const sampler = createCandidateSampler(args.seed);
  const coarseCandidates = buildCoarseCandidates(optimizationPlan, sampler);
  process.stdout.write(`Coarse candidates: ${coarseCandidates.length}\n`);
  const coarseResults = await evaluateCandidateBatch({
    label: 'coarse',
    candidates: coarseCandidates,
    offset: 0,
    total: Math.max(1, optimizationPlan.totalIterations),
    trackContexts,
    converter,
    runDir,
    args,
    sf2Path,
    midiToWavScriptPath
  });

  const rankedCoarse = [...coarseResults].sort((left, right) => left.aggregate.objective - right.aggregate.objective);
  const refineCandidates = buildRefineCandidates(optimizationPlan, sampler, rankedCoarse);
  process.stdout.write(`Refine candidates: ${refineCandidates.length}\n`);
  const refineResults = await evaluateCandidateBatch({
    label: 'refine',
    candidates: refineCandidates,
    offset: coarseResults.length,
    total: Math.max(1, coarseResults.length + refineCandidates.length),
    trackContexts,
    converter,
    runDir,
    args,
    sf2Path,
    midiToWavScriptPath
  });

  const candidateResults = [...coarseResults, ...refineResults];
  if (candidateResults.length === 0) {
    throw new Error('No candidate was evaluated. Check iterations and candidate constraints.');
  }

  const sorted = [...candidateResults].sort((left, right) => left.aggregate.objective - right.aggregate.objective);
  const best = sorted[0];
  const phaseStats = candidateResults.reduce((acc, entry) => {
    const phase = String(entry.phase || 'coarse');
    if (!acc[phase]) {
      acc[phase] = {
        count: 0,
        bestObjective: Number.POSITIVE_INFINITY
      };
    }
    acc[phase].count += 1;
    acc[phase].bestObjective = Math.min(acc[phase].bestObjective, toFiniteNumber(entry.aggregate?.objective, 1e9));
    return acc;
  }, {});

  const summary = {
    generatedAt: new Date().toISOString(),
    projectRoot: PROJECT_ROOT,
    inputDir,
    trackCount: trackContexts.length,
    optimizationPlan: {
      ...optimizationPlan,
      executed: candidateResults.length,
      phaseStats: Object.fromEntries(
        Object.entries(phaseStats).map(([phase, stats]) => [
          phase,
          {
            count: stats.count,
            bestObjective: round(stats.bestObjective, 6)
          }
        ])
      )
    },
    args: {
      iterations: args.iterations,
      seed: args.seed,
      sf2Path,
      forceMidiDuration: args.forceMidiDuration,
      midiDurationToleranceSeconds: args.midiDurationToleranceSeconds,
      runtime: {
        tempoCliBin: runtimePaths.tempoCliBin,
        tempoModelOnnx: runtimePaths.tempoModelOnnx,
        tempoOnnxLibDir: runtimePaths.tempoOnnxLibDir,
        neuralnoteCliBin: runtimePaths.neuralnoteCliBin,
        neuralnoteModelDir: runtimePaths.neuralnoteModelDir,
        neuralnoteOnnxLibDir: runtimePaths.neuralnoteOnnxLibDir
      },
      tempoQuantization: {
        stepBpm: args.tempoQuantStepBpm,
        minBpm: args.tempoMinBpm,
        maxBpm: args.tempoMaxBpm,
        decimals: args.tempoDecimals,
        globalStdMultiplier: args.tempoGlobalStdMultiplier
      },
      sync: {
        strategy: args.syncStrategy,
        harmonicCount: args.syncHarmonicCount,
        maxLagSeconds: args.syncMaxLagSeconds
      },
      welch: {
        sampleRate: args.welchSampleRate,
        nperseg: args.welchNperseg,
        noverlap: args.welchOverlap,
        nfft: args.welchNfft,
        minHz: args.welchMinHz,
        maxHz: args.welchMaxHz,
        durationToleranceSeconds: args.durationToleranceSeconds
      }
    },
    tempoPreview: trackContexts.map((track) => ({
      inputPath: track.inputPath,
      inputDurationSeconds: round(track.inputDurationSeconds, 6),
      rawBpm: round(track.tempo.raw.bpm, 6),
      quantizedBpm: round(track.tempo.quantized.bpm, 6),
      strategy: track.tempo.consistency.strategy,
      rawTempoPoints: Array.isArray(track.tempo.raw.tempoMap) ? track.tempo.raw.tempoMap.length : 0,
      quantizedTempoPoints: Array.isArray(track.tempo.quantized.tempoMap) ? track.tempo.quantized.tempoMap.length : 0,
      variableMeanBpm: round(track.tempo.consistency.stats.variableMeanBpm, 6),
      variableStdBpm: round(track.tempo.consistency.stats.variableStdBpm, 6),
      globalCheckLowerBoundBpm: round(track.tempo.consistency.stats.lowerBound, 6),
      globalCheckUpperBoundBpm: round(track.tempo.consistency.stats.upperBound, 6)
    })),
    best: {
      id: best.id,
      phase: best.phase,
      preset: best.preset,
      aggregate: best.aggregate,
      cliArgs: buildBestPresetCliArgs(best.preset)
    },
    candidates: candidateResults
  };

  const summaryPath = path.join(runDir, 'summary.json');
  const bestPresetPath = path.join(runDir, 'best-preset.json');
  await fs.writeFile(summaryPath, `${JSON.stringify(summary, null, 2)}\n`, 'utf8');
  await fs.writeFile(bestPresetPath, `${JSON.stringify(best.preset, null, 2)}\n`, 'utf8');

  process.stdout.write('\nOptimization completed.\n');
  process.stdout.write(`Best objective: ${best.aggregate.objective}\n`);
  process.stdout.write(`Best preset: ${JSON.stringify(best.preset)}\n`);
  process.stdout.write(`Summary: ${toProjectRelative(summaryPath)}\n`);
  process.stdout.write(`Best preset JSON: ${toProjectRelative(bestPresetPath)}\n`);

  shutdownTempoBpmDaemon();
}

main().catch((error) => {
  shutdownTempoBpmDaemon();
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.stderr.write(`${usage()}\n`);
  process.exitCode = 1;
});
