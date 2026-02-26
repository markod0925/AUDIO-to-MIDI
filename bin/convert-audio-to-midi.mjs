#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { createAudioToMidiConverter as createLegacyConverter } from '../src/index.mjs';
import { createAudioToMidiConverter as createNeuralNoteConverter } from '../src/neuralnote.mjs';
import { compareAudioFilesWelch } from '../src/audio-welch-compare.mjs';
import { estimateTempoFromAudioFile } from '../src/tempo-bpm.mjs';

const TEMPO_BPM_MIN = 20;
const TEMPO_BPM_MAX = 300;

function parseBooleanFlag(rawValue, flagName) {
  const normalized = String(rawValue ?? '')
    .trim()
    .toLowerCase();
  if (normalized === '1' || normalized === 'true' || normalized === 'yes' || normalized === 'on') return true;
  if (normalized === '0' || normalized === 'false' || normalized === 'no' || normalized === 'off') return false;
  throw new Error(`Invalid value for ${flagName}. Use true/false (or 1/0).`);
}

function parseNumberFlag(rawValue, flagName) {
  const parsed = Number(rawValue);
  if (!Number.isFinite(parsed)) {
    throw new Error(`Invalid value for ${flagName}. Expected a number.`);
  }
  return parsed;
}

function parseIntegerFlag(rawValue, flagName) {
  const parsed = Number(rawValue);
  if (!Number.isInteger(parsed)) {
    throw new Error(`Invalid value for ${flagName}. Expected an integer.`);
  }
  return parsed;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function parseTempoMapEntry(entry) {
  if (!entry || typeof entry !== 'object') return null;
  const rawTime = Number(entry.timeSeconds ?? entry.time ?? entry.seconds ?? entry.t);
  const rawBpm = Number(entry.bpm ?? entry.tempo ?? entry.value);
  if (!Number.isFinite(rawTime) || rawTime < 0) return null;
  if (!Number.isFinite(rawBpm) || rawBpm <= 0) return null;
  return {
    timeSeconds: rawTime,
    bpm: clamp(rawBpm, TEMPO_BPM_MIN, TEMPO_BPM_MAX)
  };
}

function normalizeTempoMap(rawTempoMap) {
  if (!Array.isArray(rawTempoMap)) return [];
  const parsed = rawTempoMap.map((entry) => parseTempoMapEntry(entry)).filter(Boolean);
  if (parsed.length === 0) return [];
  parsed.sort((left, right) => left.timeSeconds - right.timeSeconds);
  const deduped = [];
  for (const point of parsed) {
    const last = deduped[deduped.length - 1];
    if (last && Math.abs(last.timeSeconds - point.timeSeconds) < 1e-6) {
      deduped[deduped.length - 1] = point;
      continue;
    }
    deduped.push(point);
  }
  return deduped;
}

async function loadTempoMapFromJson(tempoMapJsonPath) {
  const fileContent = await fs.readFile(tempoMapJsonPath, 'utf8');
  let parsed;
  try {
    parsed = JSON.parse(fileContent);
  } catch (error) {
    throw new Error(`Invalid JSON in --tempo-map-json (${tempoMapJsonPath}): ${error.message}`);
  }

  const candidate = Array.isArray(parsed)
    ? parsed
    : Array.isArray(parsed?.tempo_map)
      ? parsed.tempo_map
      : Array.isArray(parsed?.tempoMap)
        ? parsed.tempoMap
        : null;
  if (!candidate) {
    throw new Error(`--tempo-map-json must contain an array, "tempo_map", or "tempoMap": ${tempoMapJsonPath}`);
  }
  const normalized = normalizeTempoMap(candidate);
  if (normalized.length === 0) {
    throw new Error(`--tempo-map-json does not include valid tempo points: ${tempoMapJsonPath}`);
  }
  return normalized;
}

function parseArgs(argv) {
  const args = {
    mode: 'neuralnote',
    tempoEstimation: true,
    tempoBackend: 'onnx',
    tempoModel: 'fcn',
    tempoInterpolate: true,
    tempoLocalMap: true,
    compareWelch: false,
    welchSampleRate: 22050,
    welchNperseg: 4096,
    welchOverlap: 2048,
    welchNfft: 4096,
    midiToWavPython: 'python3',
    forceMidiDuration: true,
    midiDurationToleranceSeconds: 0.01
  };
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const next = argv[i + 1];
    if (token === '--input' && next) {
      args.input = next;
      i += 1;
    } else if (token === '--output' && next) {
      args.output = next;
      i += 1;
    } else if (token === '--mode' && next) {
      args.mode = next.toLowerCase();
      i += 1;
    } else if (token === '--model-dir' && next) {
      args.modelDir = next;
      i += 1;
    } else if (token === '--cli-bin' && next) {
      args.cliBin = next;
      i += 1;
    } else if (token === '--onnx-lib-dir' && next) {
      args.onnxLibDir = next;
      i += 1;
    } else if (token === '--diag') {
      args.diag = true;
    } else if (token === '--diag-watchdog-ms' && next) {
      args.diagWatchdogMs = Number(next);
      i += 1;
    } else if (token === '--diag-stall-ms' && next) {
      args.diagStallMs = Number(next);
      i += 1;
    } else if (token === '--diag-timeout-ms' && next) {
      args.diagTimeoutMs = Number(next);
      i += 1;
    } else if (token === '--nn-note-sensitivity' && next) {
      args.nnNoteSensitivity = parseNumberFlag(next, '--nn-note-sensitivity');
      i += 1;
    } else if (token === '--nn-model-confidence-threshold' && next) {
      args.nnModelConfidenceThreshold = parseNumberFlag(next, '--nn-model-confidence-threshold');
      i += 1;
    } else if (token === '--nn-split-sensitivity' && next) {
      args.nnSplitSensitivity = parseNumberFlag(next, '--nn-split-sensitivity');
      i += 1;
    } else if (token === '--nn-note-segmentation-threshold' && next) {
      args.nnNoteSegmentationThreshold = parseNumberFlag(next, '--nn-note-segmentation-threshold');
      i += 1;
    } else if (token === '--nn-min-note-ms' && next) {
      args.nnMinNoteMs = parseNumberFlag(next, '--nn-min-note-ms');
      i += 1;
    } else if (token === '--nn-melodia-trick' && next) {
      args.nnMelodiaTrick = parseBooleanFlag(next, '--nn-melodia-trick');
      i += 1;
    } else if (token === '--nn-min-pitch-hz' && next) {
      args.nnMinPitchHz = parseNumberFlag(next, '--nn-min-pitch-hz');
      i += 1;
    } else if (token === '--nn-max-pitch-hz' && next) {
      args.nnMaxPitchHz = parseNumberFlag(next, '--nn-max-pitch-hz');
      i += 1;
    } else if (token === '--nn-energy-tolerance' && next) {
      args.nnEnergyTolerance = parseNumberFlag(next, '--nn-energy-tolerance');
      i += 1;
    } else if (token === '--tempo-bpm' && next) {
      args.tempoBpm = parseNumberFlag(next, '--tempo-bpm');
      i += 1;
    } else if (token === '--tempo-estimation' && next) {
      args.tempoEstimation = parseBooleanFlag(next, '--tempo-estimation');
      i += 1;
    } else if (token === '--tempo-backend' && next) {
      args.tempoBackend = String(next);
      i += 1;
    } else if (token === '--tempo-model' && next) {
      args.tempoModel = String(next);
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
    } else if (token === '--tempo-interpolate' && next) {
      args.tempoInterpolate = parseBooleanFlag(next, '--tempo-interpolate');
      i += 1;
    } else if (token === '--tempo-local-map' && next) {
      args.tempoLocalMap = parseBooleanFlag(next, '--tempo-local-map');
      i += 1;
    } else if (token === '--tempo-map-json' && next) {
      args.tempoMapJson = String(next);
      i += 1;
    } else if (token === '--compare-welch' && next) {
      args.compareWelch = parseBooleanFlag(next, '--compare-welch');
      i += 1;
    } else if (token === '--sf2' && next) {
      args.sf2 = String(next);
      i += 1;
    } else if (token === '--midi-to-wav-script' && next) {
      args.midiToWavScript = String(next);
      i += 1;
    } else if (token === '--midi-to-wav-python' && next) {
      args.midiToWavPython = String(next);
      i += 1;
    } else if (token === '--compare-wav-output' && next) {
      args.compareWavOutput = String(next);
      i += 1;
    } else if (token === '--welch-report' && next) {
      args.welchReport = String(next);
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
    } else if (token === '--force-midi-duration' && next) {
      args.forceMidiDuration = parseBooleanFlag(next, '--force-midi-duration');
      i += 1;
    } else if (token === '--midi-duration-tolerance-sec' && next) {
      args.midiDurationToleranceSeconds = parseNumberFlag(next, '--midi-duration-tolerance-sec');
      i += 1;
    }
  }
  return args;
}

function validateMode(rawMode) {
  if (rawMode === 'legacy' || rawMode === 'neuralnote') return rawMode;
  throw new Error(`Unsupported mode "${rawMode}". Use "legacy" or "neuralnote".`);
}

function resolveCliBaseName(baseName) {
  return process.platform === 'win32' ? `${baseName}.exe` : baseName;
}

function resolveOnnxRuntimeSubdir() {
  return process.platform === 'win32' ? 'windows-x64' : 'linux-x64';
}

function buildConverter(mode, args) {
  if (mode === 'neuralnote') {
    return createNeuralNoteConverter({
      modelDir: args.modelDir ? path.resolve(args.modelDir) : path.resolve(process.cwd(), 'third_party/neuralnote_core/modeldata'),
      modelDirLabel: args.modelDir || 'third_party/neuralnote_core/modeldata',
      cliBinaryPath: args.cliBin
        ? path.resolve(args.cliBin)
        : path.resolve(process.cwd(), 'third_party/neuralnote_core/bin', resolveCliBaseName('nn_transcriber_cli')),
      onnxLibDir: args.onnxLibDir
        ? path.resolve(args.onnxLibDir)
        : path.resolve(process.cwd(), 'third_party/onnxruntime', resolveOnnxRuntimeSubdir(), 'lib')
    });
  }

  return createLegacyConverter({
    modelDir: args.modelDir ? path.resolve(args.modelDir) : path.resolve(process.cwd(), 'assets/models/basic-pitch'),
    modelDirLabel: args.modelDir || 'assets/models/basic-pitch'
  });
}

function ensureWelchComparisonArgs(args) {
  if (args.compareWelch !== true) return;
  if (!String(args.sf2 || '').trim()) {
    throw new Error('Missing --sf2 <soundfont.sf2>. Required when --compare-welch true.');
  }
  if (!String(args.midiToWavPython || '').trim()) {
    throw new Error('Missing --midi-to-wav-python value.');
  }
}

async function decodeAudioDurationSecondsFromBuffer(buffer) {
  const { default: decodeAudio } = await import('audio-decode');
  const decoded = await decodeAudio(Buffer.from(buffer));
  const sampleRate = Math.max(1, Number(decoded?.sampleRate) || 22050);
  const channels = Array.isArray(decoded?._channelData)
    ? decoded._channelData
    : Array.isArray(decoded?.channelData)
      ? decoded.channelData
      : [];
  const firstChannel = channels[0];
  const frameCount = Math.max(0, Number(firstChannel?.length) || 0);
  return frameCount / sampleRate;
}

async function normalizeMidiDurationBuffer(midiBuffer, targetDurationSeconds, options = {}) {
  const toneMidiModule = await import('@tonejs/midi');
  const toneMidiExports =
    toneMidiModule?.default && typeof toneMidiModule.default === 'object' ? toneMidiModule.default : toneMidiModule;
  const Midi = toneMidiExports?.Midi;
  if (typeof Midi !== 'function') {
    throw new Error('MIDI parser dependency is not available.');
  }
  const midi = new Midi(Buffer.from(midiBuffer));
  const toleranceSeconds = Math.max(0, Number(options.toleranceSeconds) || 0.01);
  const target = Math.max(0, Number(targetDurationSeconds) || 0);

  let currentDuration = 0;
  for (const track of midi.tracks) {
    for (const note of track.notes) {
      const start = Math.max(0, Number(note.time) || 0);
      const duration = Math.max(0, Number(note.duration) || 0);
      currentDuration = Math.max(currentDuration, start + duration);
    }
  }

  if (target <= 0 || currentDuration <= 0) {
    return {
      midiBuffer: Buffer.from(midiBuffer),
      applied: false,
      currentDurationSeconds: currentDuration,
      targetDurationSeconds: target,
      normalizedDurationSeconds: currentDuration,
      scale: 1
    };
  }

  const delta = Math.abs(currentDuration - target);
  if (delta <= toleranceSeconds) {
    return {
      midiBuffer: Buffer.from(midiBuffer),
      applied: false,
      currentDurationSeconds: currentDuration,
      targetDurationSeconds: target,
      normalizedDurationSeconds: currentDuration,
      scale: 1
    };
  }

  const scale = target / currentDuration;
  for (const track of midi.tracks) {
    for (const note of track.notes) {
      note.time = Math.max(0, Number(note.time) || 0) * scale;
      note.duration = Math.max(0.001, (Number(note.duration) || 0) * scale);
    }
  }

  const normalizedBuffer = Buffer.from(midi.toArray());
  return {
    midiBuffer: normalizedBuffer,
    applied: true,
    currentDurationSeconds: currentDuration,
    targetDurationSeconds: target,
    normalizedDurationSeconds: target,
    scale
  };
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
  midiPath,
  wavPath,
  sf2Path,
  pythonBin,
  midiToWavScriptPath,
  sampleRate
}) {
  const commandArgs = [
    midiToWavScriptPath,
    '--input',
    midiPath,
    '--output',
    wavPath,
    '--sf2',
    sf2Path,
    '--sample-rate',
    `${sampleRate}`
  ];

  const { stdout, stderr } = await runCommand(pythonBin, commandArgs);
  const normalizedStdout = String(stdout || '').trim();
  const normalizedStderr = String(stderr || '').trim();
  if (normalizedStdout) {
    process.stdout.write(`${normalizedStdout}\n`);
  }
  if (normalizedStderr) {
    process.stderr.write(`${normalizedStderr}\n`);
  }
}

function toFixed(value, digits) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 'nan';
  return numeric.toFixed(digits);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const mode = validateMode(args.mode);
  ensureWelchComparisonArgs(args);
  if (!args.input || !args.output) {
    throw new Error(
      'Usage: convert-audio-to-midi --input <track.wav|mp3|ogg> --output <track.mid> [--mode legacy|neuralnote] [--model-dir <path>] [--cli-bin <path>] [--onnx-lib-dir <path>] [--diag] [--diag-watchdog-ms <ms>] [--diag-stall-ms <ms>] [--diag-timeout-ms <ms>] [--tempo-bpm <bpm>] [--tempo-estimation <true|false>] [--tempo-backend <onnx|legacy>] [--tempo-model <name>] [--tempo-python <python-bin>] [--tempo-cli-bin <path>] [--tempo-model-onnx <path>] [--tempo-onnx-lib-dir <path>] [--tempo-interpolate <true|false>] [--tempo-local-map <true|false>] [--tempo-map-json <path>] [--force-midi-duration <true|false>] [--midi-duration-tolerance-sec <sec>] [--compare-welch <true|false>] [--sf2 <soundfont.sf2>] [--midi-to-wav-python <python-bin>] [--midi-to-wav-script <path>] [--compare-wav-output <path>] [--welch-report <path>] [--welch-sample-rate <hz>] [--welch-nperseg <samples>] [--welch-overlap <samples>] [--welch-nfft <samples>] [--nn-note-sensitivity <0..1>] [--nn-model-confidence-threshold <0..1>] [--nn-split-sensitivity <0..1>] [--nn-note-segmentation-threshold <0..1>] [--nn-min-note-ms <ms>] [--nn-melodia-trick <true|false>] [--nn-min-pitch-hz <hz>] [--nn-max-pitch-hz <hz>] [--nn-energy-tolerance <int>]'
    );
  }

  const converter = buildConverter(mode, args);
  const diagnosticsEnabled = mode === 'neuralnote' && (args.diag || process.env.GH_NEURALNOTE_DIAGNOSTICS === '1');
  const diagnostics = diagnosticsEnabled
    ? {
        enabled: true,
        ...(Number.isFinite(args.diagWatchdogMs) ? { watchdogIntervalMs: Math.max(1000, Math.round(args.diagWatchdogMs)) } : {}),
        ...(Number.isFinite(args.diagStallMs) ? { stallWarningMs: Math.max(1000, Math.round(args.diagStallMs)) } : {}),
        ...(Number.isFinite(args.diagTimeoutMs) ? { maxRuntimeMs: Math.max(1000, Math.round(args.diagTimeoutMs)) } : {}),
        logger: (event, payload) => {
          process.stderr.write(`[diag:${event}] ${JSON.stringify(payload)}\n`);
        }
      }
    : undefined;

  const neuralnotePreset =
    mode === 'neuralnote'
      ? {
          ...(Number.isFinite(args.nnNoteSensitivity) ? { noteSensitivity: args.nnNoteSensitivity } : {}),
          ...(Number.isFinite(args.nnModelConfidenceThreshold)
            ? { modelConfidenceThreshold: args.nnModelConfidenceThreshold }
            : {}),
          ...(Number.isFinite(args.nnSplitSensitivity) ? { splitSensitivity: args.nnSplitSensitivity } : {}),
          ...(Number.isFinite(args.nnNoteSegmentationThreshold)
            ? { noteSegmentationThreshold: args.nnNoteSegmentationThreshold }
            : {}),
          ...(Number.isFinite(args.nnMinNoteMs) ? { minNoteDurationMs: args.nnMinNoteMs } : {}),
          ...(typeof args.nnMelodiaTrick === 'boolean' ? { melodiaTrick: args.nnMelodiaTrick } : {}),
          ...(Number.isFinite(args.nnMinPitchHz) ? { minPitchHz: args.nnMinPitchHz } : {}),
          ...(Number.isFinite(args.nnMaxPitchHz) ? { maxPitchHz: args.nnMaxPitchHz } : {}),
          ...(Number.isFinite(args.nnEnergyTolerance) ? { energyTolerance: args.nnEnergyTolerance } : {})
        }
      : undefined;

  const resolvedInputPath = path.resolve(args.input);
  const resolvedOutputPath = path.resolve(args.output);
  const sourceBuffer = await fs.readFile(resolvedInputPath);
  let tempoBpm = Number.isFinite(args.tempoBpm) ? Number(args.tempoBpm) : undefined;
  let tempoMap = [];

  if (args.tempoMapJson) {
    const resolvedTempoMapJsonPath = path.resolve(args.tempoMapJson);
    tempoMap = await loadTempoMapFromJson(resolvedTempoMapJsonPath);
    process.stdout.write(`[tempo] Loaded tempo map: ${tempoMap.length} points (${resolvedTempoMapJsonPath})\n`);
    if (!Number.isFinite(tempoBpm)) {
      tempoBpm = tempoMap[0].bpm;
    }
  }

  if (!Number.isFinite(tempoBpm) && args.tempoEstimation !== false) {
    const tempoEstimate = await estimateTempoFromAudioFile(resolvedInputPath, {
      backend: args.tempoBackend || process.env.TEMPO_CNN_BACKEND || 'onnx',
      model: args.tempoModel || 'fcn',
      pythonBin: args.tempoPython,
      tempoCliBin: args.tempoCliBin,
      tempoModelOnnxPath: args.tempoModelOnnx,
      onnxLibDir: args.tempoOnnxLibDir,
      interpolate: args.tempoInterpolate !== false,
      localTempo: args.tempoLocalMap !== false
    });
    tempoBpm = tempoEstimate.bpm;
    if (tempoMap.length === 0 && Array.isArray(tempoEstimate.tempoMap)) {
      tempoMap = tempoEstimate.tempoMap;
    }
    process.stdout.write(`[tempo] Estimated BPM: ${tempoBpm.toFixed(3)} (${args.tempoModel || 'fcn'})\n`);
    if (tempoMap.length > 0) {
      process.stdout.write(`[tempo] Local tempo points: ${tempoMap.length}\n`);
    }
  }

  const rawMidiBuffer = await converter.convertAudioBufferToMidiBuffer(sourceBuffer, path.extname(args.input), {
    conversionPreset: 'balanced',
    ...(Number.isFinite(tempoBpm) ? { tempoBpm } : {}),
    ...(tempoMap.length > 0 ? { tempoMap } : {}),
    ...(mode === 'neuralnote' && neuralnotePreset ? { neuralnotePreset } : {}),
    ...(diagnostics ? { diagnostics } : {}),
    onProgress: ({ stage, progress }) => {
      const percent = Math.round((Number(progress) || 0) * 100);
      process.stdout.write(`[${percent}%] ${stage}\n`);
    }
  });

  let midiBuffer = rawMidiBuffer;
  if (args.forceMidiDuration === true) {
    const sourceDurationSeconds = await decodeAudioDurationSecondsFromBuffer(sourceBuffer);
    const normalized = await normalizeMidiDurationBuffer(rawMidiBuffer, sourceDurationSeconds, {
      toleranceSeconds: args.midiDurationToleranceSeconds
    });
    midiBuffer = normalized.midiBuffer;
    process.stdout.write(
      `[sync] MIDI duration normalization: applied=${normalized.applied ? 'true' : 'false'} `
        + `scale=${Number(normalized.scale || 1).toFixed(6)} `
        + `source=${Number(normalized.targetDurationSeconds || 0).toFixed(3)}s `
        + `midi=${Number(normalized.currentDurationSeconds || 0).toFixed(3)}s\n`
    );
  }

  await fs.writeFile(resolvedOutputPath, midiBuffer);
  process.stdout.write(`Saved MIDI to ${resolvedOutputPath}\n`);

  if (args.compareWelch === true) {
    const resolvedSf2Path = path.resolve(String(args.sf2 || ''));
    const midiToWavScriptPath = args.midiToWavScript
      ? path.resolve(args.midiToWavScript)
      : path.resolve(process.cwd(), 'scripts/midi_to_wav.py');
    const defaultRenderedWavPath =
      resolvedOutputPath.match(/\.midi?$/i) !== null
        ? resolvedOutputPath.replace(/\.midi?$/i, '.render.wav')
        : `${resolvedOutputPath}.render.wav`;
    const resolvedRenderedWavPath = args.compareWavOutput
      ? path.resolve(args.compareWavOutput)
      : defaultRenderedWavPath;
    const resolvedWelchReportPath = args.welchReport
      ? path.resolve(args.welchReport)
      : `${resolvedOutputPath}.welch.json`;

    try {
      await fs.access(resolvedSf2Path);
    } catch {
      throw new Error(`SoundFont file not found: ${resolvedSf2Path}`);
    }
    try {
      await fs.access(midiToWavScriptPath);
    } catch {
      throw new Error(`MIDI->WAV script not found: ${midiToWavScriptPath}`);
    }

    await fs.mkdir(path.dirname(resolvedRenderedWavPath), { recursive: true });
    await fs.mkdir(path.dirname(resolvedWelchReportPath), { recursive: true });

    process.stdout.write(`[analysis] Rendering MIDI to WAV (${resolvedRenderedWavPath})...\n`);
    await renderMidiToWav({
      midiPath: resolvedOutputPath,
      wavPath: resolvedRenderedWavPath,
      sf2Path: resolvedSf2Path,
      pythonBin: args.midiToWavPython,
      midiToWavScriptPath,
      sampleRate: args.welchSampleRate
    });

    process.stdout.write('[analysis] Computing Welch PSD and spectral comparison...\n');
    const welchComparison = await compareAudioFilesWelch(
      {
        referenceAudioPath: resolvedInputPath,
        renderedAudioPath: resolvedRenderedWavPath
      },
      {
        sampleRate: args.welchSampleRate,
        nperseg: args.welchNperseg,
        noverlap: args.welchOverlap,
        nfft: args.welchNfft
      }
    );

    const report = {
      generatedAt: new Date().toISOString(),
      files: {
        inputAudioPath: resolvedInputPath,
        midiPath: resolvedOutputPath,
        renderedWavPath: resolvedRenderedWavPath,
        sf2Path: resolvedSf2Path
      },
      comparison: welchComparison
    };
    await fs.writeFile(resolvedWelchReportPath, JSON.stringify(report, null, 2));
    process.stdout.write(`[analysis] Welch report saved to ${resolvedWelchReportPath}\n`);
    process.stdout.write(
      `[analysis] cosine=${toFixed(welchComparison.metrics.cosineSimilarity, 6)} `
        + `rmse_db=${toFixed(welchComparison.metrics.rmseDb, 4)} `
        + `mae_db=${toFixed(welchComparison.metrics.maeDb, 4)} `
        + `spectral_convergence=${toFixed(welchComparison.metrics.spectralConvergence, 6)}\n`
    );
  }
}

main().catch((err) => {
  process.stderr.write(`${err?.message || String(err)}\n`);
  process.exitCode = 1;
});
