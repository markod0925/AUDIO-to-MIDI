#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import { performance } from 'node:perf_hooks';
import { createAudioToMidiConverter as createLegacyConverter } from '../src/index.mjs';
import { createAudioToMidiConverter as createNeuralNoteConverter } from '../src/neuralnote.mjs';
import { estimateTempoFromAudioFile, shutdownTempoBpmDaemon } from '../src/tempo-bpm.mjs';

const PROJECT_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const INPUT_DIR_CANDIDATES = ['Audio/mp3', 'audio/mp3'];
const SUPPORTED_CLI_MODES = new Set(['legacy', 'neuralnote']);
const DEFAULT_CLI_MODE = 'neuralnote';

function resolveCliBaseName(baseName) {
  return process.platform === 'win32' ? `${baseName}.exe` : baseName;
}

function resolveOnnxRuntimeSubdir() {
  return process.platform === 'win32' ? 'windows-x64' : 'linux-x64';
}

function normalizeText(value) {
  return String(value || '').trim();
}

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

function toErrorMessage(error) {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === 'string') return error;
  return String(error);
}

function formatSeconds(value) {
  const safeValue = Number.isFinite(value) ? value : 0;
  return safeValue.toFixed(2);
}

function roundSeconds(value, decimals = 3) {
  if (!Number.isFinite(value)) return 0;
  const scale = 10 ** Math.max(0, Math.min(6, Math.floor(decimals)));
  return Math.round(value * scale) / scale;
}

function parseArgs(argv) {
  const args = {
    cliMode: DEFAULT_CLI_MODE,
    tempoEstimation: true,
    tempoBackend: 'onnx',
    tempoModel: 'fcn',
    tempoInterpolate: true,
    tempoLocalMap: true,
    forceMidiDuration: true,
    midiDurationToleranceSeconds: 0.01
  };

  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const next = argv[i + 1];

    if (token === '--input-dir' && next) {
      args.inputDir = next;
      i += 1;
      continue;
    }

    if (token === '--output-dir' && next) {
      args.outputDir = next;
      i += 1;
      continue;
    }

    if (token === '--cli-mode' && next) {
      args.cliMode = next.toLowerCase();
      i += 1;
      continue;
    }

    if (token === '--tempo-bpm' && next) {
      args.tempoBpm = parseNumberFlag(next, '--tempo-bpm');
      i += 1;
      continue;
    }

    if (token === '--tempo-estimation' && next) {
      args.tempoEstimation = parseBooleanFlag(next, '--tempo-estimation');
      i += 1;
      continue;
    }

    if (token === '--tempo-backend' && next) {
      args.tempoBackend = normalizeText(next) || 'onnx';
      i += 1;
      continue;
    }

    if (token === '--tempo-model' && next) {
      args.tempoModel = normalizeText(next) || 'fcn';
      i += 1;
      continue;
    }

    if (token === '--tempo-python' && next) {
      args.tempoPython = normalizeText(next);
      i += 1;
      continue;
    }

    if (token === '--tempo-cli-bin' && next) {
      args.tempoCliBin = normalizeText(next);
      i += 1;
      continue;
    }

    if (token === '--tempo-model-onnx' && next) {
      args.tempoModelOnnx = normalizeText(next);
      i += 1;
      continue;
    }

    if (token === '--tempo-onnx-lib-dir' && next) {
      args.tempoOnnxLibDir = normalizeText(next);
      i += 1;
      continue;
    }

    if (token === '--tempo-interpolate' && next) {
      args.tempoInterpolate = parseBooleanFlag(next, '--tempo-interpolate');
      i += 1;
      continue;
    }

    if (token === '--tempo-local-map' && next) {
      args.tempoLocalMap = parseBooleanFlag(next, '--tempo-local-map');
      i += 1;
      continue;
    }

    if (token === '--timings-json' && next) {
      args.timingsJson = normalizeText(next);
      i += 1;
      continue;
    }

    if (token === '--force-midi-duration' && next) {
      args.forceMidiDuration = parseBooleanFlag(next, '--force-midi-duration');
      i += 1;
      continue;
    }

    if (token === '--midi-duration-tolerance-sec' && next) {
      args.midiDurationToleranceSeconds = parseNumberFlag(next, '--midi-duration-tolerance-sec');
      i += 1;
      continue;
    }

    if (token === '--help' || token === '-h') {
      args.help = true;
      continue;
    }

    throw new Error(`Unknown argument: ${token}`);
  }

  if (!SUPPORTED_CLI_MODES.has(args.cliMode)) {
    throw new Error(`Invalid --cli-mode "${args.cliMode}". Supported values: legacy, neuralnote.`);
  }

  return args;
}

function usage() {
  return [
    'Usage: node scripts/convert-all-mp3-to-midi.mjs',
    '  [--input-dir <Audio/mp3>]',
    '  [--output-dir <Audio/midi>]',
    '  [--cli-mode <legacy|neuralnote>]',
    '  [--tempo-bpm <bpm>]',
    '  [--tempo-estimation <true|false>]',
    '  [--tempo-backend <onnx|legacy>]',
    '  [--tempo-model <name>]',
    '  [--tempo-python <python-bin>]',
    '  [--tempo-cli-bin <path>]',
    '  [--tempo-model-onnx <path>]',
    '  [--tempo-onnx-lib-dir <path>]',
    '  [--tempo-interpolate <true|false>]',
    '  [--tempo-local-map <true|false>]',
    '  [--force-midi-duration <true|false>]',
    '  [--midi-duration-tolerance-sec <sec>]',
    '  [--timings-json <path>]',
    '',
    'Default input dir search order:',
    '  1) ./Audio/mp3',
    '  2) ./audio/mp3',
    '',
    'Output structure:',
    '  <output-dir>/legacy/*.mid',
    '  <output-dir>/neuralnote/*.mid',
    '  <output-dir>/cli/*.mid'
  ].join('\n');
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

function runCliConversion({
  inputPath,
  outputPath,
  cliMode,
  tempoBpm,
  tempoMapJsonPath,
  tempoBackend,
  tempoPython,
  tempoCliBin,
  tempoModelOnnx,
  tempoOnnxLibDir,
  tempoModel,
  forceMidiDuration,
  midiDurationToleranceSeconds
}) {
  return new Promise((resolve, reject) => {
    const cliScriptPath = path.join(PROJECT_ROOT, 'bin', 'convert-audio-to-midi.mjs');
    const args = [cliScriptPath, '--input', inputPath, '--output', outputPath, '--mode', cliMode];
    if (tempoBackend) {
      args.push('--tempo-backend', tempoBackend);
    }
    if (tempoPython) {
      args.push('--tempo-python', tempoPython);
    }
    if (tempoCliBin) {
      args.push('--tempo-cli-bin', tempoCliBin);
    }
    if (tempoModelOnnx) {
      args.push('--tempo-model-onnx', tempoModelOnnx);
    }
    if (tempoOnnxLibDir) {
      args.push('--tempo-onnx-lib-dir', tempoOnnxLibDir);
    }
    if (tempoModel) {
      args.push('--tempo-model', tempoModel);
    }
    if (Number.isFinite(tempoBpm)) {
      args.push('--tempo-bpm', `${tempoBpm}`);
    }
    if (tempoMapJsonPath) {
      args.push('--tempo-map-json', tempoMapJsonPath, '--tempo-estimation', 'false');
    }
    if (typeof forceMidiDuration === 'boolean') {
      args.push('--force-midi-duration', forceMidiDuration ? 'true' : 'false');
    }
    if (Number.isFinite(midiDurationToleranceSeconds)) {
      args.push('--midi-duration-tolerance-sec', `${midiDurationToleranceSeconds}`);
    }
    const child = spawn(process.execPath, args, {
      cwd: PROJECT_ROOT,
      stdio: ['ignore', 'pipe', 'pipe']
    });

    let stderr = '';
    let settled = false;
    const finish = (error = null) => {
      if (settled) return;
      settled = true;
      if (error) {
        reject(error);
        return;
      }
      resolve();
    };

    child.stdout.on('data', () => {
      // Drain stdout to avoid child process backpressure stalls.
    });

    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });

    child.on('error', (error) => {
      finish(error);
    });

    child.on('close', (code) => {
      if (code === 0) {
        finish();
        return;
      }

      const message = normalizeText(stderr) || `CLI converter exited with code ${code}.`;
      finish(new Error(message));
    });
  });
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

  if (target <= 0 || currentDuration <= 0 || Math.abs(currentDuration - target) <= toleranceSeconds) {
    return Buffer.from(midiBuffer);
  }

  const scale = target / currentDuration;
  for (const track of midi.tracks) {
    for (const note of track.notes) {
      note.time = Math.max(0, Number(note.time) || 0) * scale;
      note.duration = Math.max(0.001, (Number(note.duration) || 0) * scale);
    }
  }
  return Buffer.from(midi.toArray());
}

async function main() {
  const runStartMs = performance.now();
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    process.stdout.write(`${usage()}\n`);
    return;
  }

  try {
    const inputDir = await findInputDirectory(args.inputDir);
    const outputRoot = args.outputDir ? path.resolve(args.outputDir) : path.join(path.dirname(inputDir), 'midi');
    const outputDirs = {
      legacy: path.join(outputRoot, 'legacy'),
      neuralnote: path.join(outputRoot, 'neuralnote'),
      cli: path.join(outputRoot, 'cli')
    };
    const tempoMapsDir = path.join(outputRoot, 'tempo_maps');

    await Promise.all([
      ...Object.values(outputDirs).map((directoryPath) => fs.mkdir(directoryPath, { recursive: true })),
      fs.mkdir(tempoMapsDir, { recursive: true })
    ]);

    const entries = await fs.readdir(inputDir, { withFileTypes: true });
    const mp3Files = entries
      .filter((entry) => entry.isFile() && path.extname(entry.name).toLowerCase() === '.mp3')
      .map((entry) => path.join(inputDir, entry.name))
      .sort((left, right) => left.localeCompare(right));

    if (mp3Files.length === 0) {
      process.stdout.write(`No MP3 files found in ${inputDir}\n`);
      return;
    }

    process.stdout.write(`Input directory: ${inputDir}\n`);
    process.stdout.write(`Output directory: ${outputRoot}\n`);
    process.stdout.write(`CLI mode: ${args.cliMode}\n`);
    process.stdout.write(`MP3 files found: ${mp3Files.length}\n`);
    process.stdout.write(`Tempo estimation: ${args.tempoEstimation !== false ? 'enabled' : 'disabled'}\n`);
    process.stdout.write(`Tempo backend: ${args.tempoBackend || process.env.TEMPO_CNN_BACKEND || 'onnx'}\n`);
    process.stdout.write(
      `MIDI duration sync: ${args.forceMidiDuration ? `enabled (tol=${args.midiDurationToleranceSeconds}s)` : 'disabled'}\n`
    );

    const legacyConverter = createLegacyConverter({
      modelDir: path.join(PROJECT_ROOT, 'assets/models/basic-pitch'),
      modelDirLabel: 'assets/models/basic-pitch'
    });
    const neuralnoteConverter = createNeuralNoteConverter({
      modelDir: path.join(PROJECT_ROOT, 'third_party/neuralnote_core/modeldata'),
      modelDirLabel: 'third_party/neuralnote_core/modeldata',
      cliBinaryPath: path.join(PROJECT_ROOT, 'third_party/neuralnote_core/bin', resolveCliBaseName('nn_transcriber_cli')),
      onnxLibDir: path.join(PROJECT_ROOT, 'third_party/onnxruntime', resolveOnnxRuntimeSubdir(), 'lib')
    });

    process.stdout.write('Checking converter assets...\n');
    await legacyConverter.assertModelReady();
    await neuralnoteConverter.assertModelReady();

    const failures = [];
    let successCount = 0;
    const timingByFile = [];
    const timingTotals = {
      bpmSeconds: 0,
      legacySeconds: 0,
      neuralnoteSeconds: 0,
      cliSeconds: 0,
      totalSeconds: 0
    };

    for (let index = 0; index < mp3Files.length; index += 1) {
      const fileStartMs = performance.now();
      const inputPath = mp3Files[index];
      const sourceLabel = toProjectRelative(inputPath);
      const baseName = sanitizeBaseName(path.basename(inputPath)) || `track_${index + 1}`;
      const ext = path.extname(inputPath);
      let tempoBpm = Number.isFinite(args.tempoBpm) ? Number(args.tempoBpm) : undefined;
      let tempoMap = [];
      let tempoMapJsonPath = null;
      const fileTiming = {
        file: sourceLabel,
        bpmSeconds: 0,
        legacySeconds: 0,
        neuralnoteSeconds: 0,
        cliSeconds: 0,
        totalSeconds: 0,
        status: 'ok'
      };

      process.stdout.write(`\n[${index + 1}/${mp3Files.length}] ${sourceLabel}\n`);

      if (!Number.isFinite(tempoBpm) && args.tempoEstimation !== false) {
        process.stdout.write('  - bpm: estimating with tempo-cnn...\n');
        const bpmStartedMs = performance.now();
        try {
          const tempoEstimate = await estimateTempoFromAudioFile(inputPath, {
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
          tempoMap = Array.isArray(tempoEstimate.tempoMap) ? tempoEstimate.tempoMap : [];
          fileTiming.bpmSeconds = roundSeconds((performance.now() - bpmStartedMs) / 1000);
          process.stdout.write(`    estimated BPM -> ${tempoBpm.toFixed(3)}\n`);
          if (tempoMap.length > 0) {
            process.stdout.write(`    local tempo points -> ${tempoMap.length}\n`);
          }
        } catch (error) {
          fileTiming.bpmSeconds = roundSeconds((performance.now() - bpmStartedMs) / 1000);
          fileTiming.status = 'failed';
          const message = toErrorMessage(error);
          process.stdout.write(`    failed: ${message}\n`);
          failures.push({ file: sourceLabel, method: 'legacy', message: `BPM estimation failed: ${message}` });
          failures.push({ file: sourceLabel, method: 'neuralnote', message: `BPM estimation failed: ${message}` });
          failures.push({ file: sourceLabel, method: 'cli', message: `BPM estimation failed: ${message}` });
          fileTiming.totalSeconds = roundSeconds((performance.now() - fileStartMs) / 1000);
          timingByFile.push(fileTiming);
          timingTotals.bpmSeconds += fileTiming.bpmSeconds;
          timingTotals.totalSeconds += fileTiming.totalSeconds;
          continue;
        }
      }

      if (tempoMap.length > 0) {
        tempoMapJsonPath = path.join(tempoMapsDir, `${baseName}.json`);
        await fs.writeFile(
          tempoMapJsonPath,
          `${JSON.stringify({ source: sourceLabel, bpm: tempoBpm, tempo_map: tempoMap }, null, 2)}\n`,
          'utf8'
        );
      }

      const sourceBuffer = await fs.readFile(inputPath);
      const sourceDurationSeconds = args.forceMidiDuration
        ? await decodeAudioDurationSecondsFromBuffer(sourceBuffer)
        : 0;
      const legacyOutputPath = path.join(outputDirs.legacy, `${baseName}.mid`);
      const neuralnoteOutputPath = path.join(outputDirs.neuralnote, `${baseName}.mid`);
      const cliOutputPath = path.join(outputDirs.cli, `${baseName}.mid`);

      const conversions = [
        {
          method: 'legacy',
          outputPath: legacyOutputPath,
          run: async () => {
            const rawMidiBuffer = await legacyConverter.convertAudioBufferToMidiBuffer(sourceBuffer, ext, {
              conversionPreset: 'balanced',
              ...(Number.isFinite(tempoBpm) ? { tempoBpm } : {}),
              ...(tempoMap.length > 0 ? { tempoMap } : {})
            });
            const midiBuffer = args.forceMidiDuration
              ? await normalizeMidiDurationBuffer(rawMidiBuffer, sourceDurationSeconds, {
                toleranceSeconds: args.midiDurationToleranceSeconds
              })
              : rawMidiBuffer;
            await fs.writeFile(legacyOutputPath, midiBuffer);
          }
        },
        {
          method: 'neuralnote',
          outputPath: neuralnoteOutputPath,
          run: async () => {
            const rawMidiBuffer = await neuralnoteConverter.convertAudioBufferToMidiBuffer(sourceBuffer, ext, {
              conversionPreset: 'balanced',
              ...(Number.isFinite(tempoBpm) ? { tempoBpm } : {}),
              ...(tempoMap.length > 0 ? { tempoMap } : {})
            });
            const midiBuffer = args.forceMidiDuration
              ? await normalizeMidiDurationBuffer(rawMidiBuffer, sourceDurationSeconds, {
                toleranceSeconds: args.midiDurationToleranceSeconds
              })
              : rawMidiBuffer;
            await fs.writeFile(neuralnoteOutputPath, midiBuffer);
          }
        },
        {
          method: 'cli',
          outputPath: cliOutputPath,
          run: async () => {
            await runCliConversion({
              inputPath,
              outputPath: cliOutputPath,
              cliMode: args.cliMode,
              tempoBpm,
              tempoMapJsonPath,
              tempoBackend: args.tempoBackend || process.env.TEMPO_CNN_BACKEND || 'onnx',
              tempoPython: args.tempoPython,
              tempoCliBin: args.tempoCliBin,
              tempoModelOnnx: args.tempoModelOnnx,
              tempoOnnxLibDir: args.tempoOnnxLibDir,
              tempoModel: args.tempoModel || 'fcn',
              forceMidiDuration: args.forceMidiDuration,
              midiDurationToleranceSeconds: args.midiDurationToleranceSeconds
            });
          }
        }
      ];

      for (const conversion of conversions) {
        const phaseStartedMs = performance.now();
        process.stdout.write(`  - ${conversion.method}: running...\n`);
        try {
          await conversion.run();
          const elapsedSeconds = roundSeconds((performance.now() - phaseStartedMs) / 1000);
          if (conversion.method === 'legacy') fileTiming.legacySeconds = elapsedSeconds;
          if (conversion.method === 'neuralnote') fileTiming.neuralnoteSeconds = elapsedSeconds;
          if (conversion.method === 'cli') fileTiming.cliSeconds = elapsedSeconds;
          successCount += 1;
          process.stdout.write(`    saved -> ${toProjectRelative(conversion.outputPath)}\n`);
        } catch (error) {
          const elapsedSeconds = roundSeconds((performance.now() - phaseStartedMs) / 1000);
          if (conversion.method === 'legacy') fileTiming.legacySeconds = elapsedSeconds;
          if (conversion.method === 'neuralnote') fileTiming.neuralnoteSeconds = elapsedSeconds;
          if (conversion.method === 'cli') fileTiming.cliSeconds = elapsedSeconds;
          fileTiming.status = 'failed';
          const message = toErrorMessage(error);
          failures.push({
            file: sourceLabel,
            method: conversion.method,
            message
          });
          process.stdout.write(`    failed: ${message}\n`);
        }
      }

      fileTiming.totalSeconds = roundSeconds((performance.now() - fileStartMs) / 1000);
      timingByFile.push(fileTiming);
      timingTotals.bpmSeconds += fileTiming.bpmSeconds;
      timingTotals.legacySeconds += fileTiming.legacySeconds;
      timingTotals.neuralnoteSeconds += fileTiming.neuralnoteSeconds;
      timingTotals.cliSeconds += fileTiming.cliSeconds;
      timingTotals.totalSeconds += fileTiming.totalSeconds;
    }

    const totalRuns = mp3Files.length * 3;
    const wallSeconds = roundSeconds((performance.now() - runStartMs) / 1000);
    process.stdout.write('\nDone.\n');
    process.stdout.write(`Successful conversions: ${successCount}/${totalRuns}\n`);
    process.stdout.write(`Failed conversions: ${failures.length}\n`);
    process.stdout.write('\nTiming breakdown per file (seconds):\n');
    for (const entry of timingByFile) {
      process.stdout.write(
        `- ${entry.file}: bpm=${formatSeconds(entry.bpmSeconds)} legacy=${formatSeconds(entry.legacySeconds)} neuralnote=${formatSeconds(entry.neuralnoteSeconds)} cli=${formatSeconds(entry.cliSeconds)} total=${formatSeconds(entry.totalSeconds)} [${entry.status}]\n`
      );
    }
    process.stdout.write('\nTiming totals (seconds):\n');
    process.stdout.write(`- bpm: ${formatSeconds(timingTotals.bpmSeconds)}\n`);
    process.stdout.write(`- legacy: ${formatSeconds(timingTotals.legacySeconds)}\n`);
    process.stdout.write(`- neuralnote: ${formatSeconds(timingTotals.neuralnoteSeconds)}\n`);
    process.stdout.write(`- cli: ${formatSeconds(timingTotals.cliSeconds)}\n`);
    process.stdout.write(`- summed file totals: ${formatSeconds(timingTotals.totalSeconds)}\n`);
    process.stdout.write(`- wall time: ${formatSeconds(wallSeconds)}\n`);

    if (args.timingsJson) {
      const timingsOutputPath = path.resolve(args.timingsJson);
      const timingsPayload = {
        generatedAt: new Date().toISOString(),
        inputDir,
        outputDir: outputRoot,
        cliMode: args.cliMode,
        wallSeconds,
        totals: {
          bpmSeconds: roundSeconds(timingTotals.bpmSeconds),
          legacySeconds: roundSeconds(timingTotals.legacySeconds),
          neuralnoteSeconds: roundSeconds(timingTotals.neuralnoteSeconds),
          cliSeconds: roundSeconds(timingTotals.cliSeconds),
          summedFileSeconds: roundSeconds(timingTotals.totalSeconds)
        },
        files: timingByFile
      };
      await fs.mkdir(path.dirname(timingsOutputPath), { recursive: true });
      await fs.writeFile(timingsOutputPath, `${JSON.stringify(timingsPayload, null, 2)}\n`, 'utf8');
      process.stdout.write(`Timings JSON saved -> ${toProjectRelative(timingsOutputPath)}\n`);
    }

    if (failures.length > 0) {
      process.stdout.write('\nFailure details:\n');
      for (const failure of failures) {
        process.stdout.write(`- [${failure.method}] ${failure.file}: ${failure.message}\n`);
      }
      process.exitCode = 1;
    }
  } finally {
    shutdownTempoBpmDaemon();
  }
}

main().catch((error) => {
  process.stderr.write(`${toErrorMessage(error)}\n`);
  process.exitCode = 1;
});
