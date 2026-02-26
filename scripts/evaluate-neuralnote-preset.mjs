#!/usr/bin/env node
import fs from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import { performance } from 'node:perf_hooks';
import { createAudioToMidiConverter as createLegacyConverter } from '../src/index.mjs';
import { createAudioToMidiConverter as createNeuralNoteConverter } from '../src/neuralnote.mjs';

const PROJECT_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const INPUT_DIR_CANDIDATES = ['Audio/mp3', 'audio/mp3'];
const TIME_BUCKET_SECONDS = 0.05;
const DURATION_BUCKET_SECONDS = 0.05;

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function round(value, decimals = 6) {
  if (!Number.isFinite(value)) return 0;
  const scale = 10 ** Math.max(0, Math.min(9, Math.floor(decimals)));
  return Math.round(value * scale) / scale;
}

function normalizeText(value) {
  return String(value || '').trim();
}

function toProjectRelative(filePath) {
  return path.relative(PROJECT_ROOT, filePath) || '.';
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

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const next = argv[i + 1];
    if (token === '--input-dir' && next) {
      args.inputDir = next;
      i += 1;
    } else if (token === '--output-dir' && next) {
      args.outputDir = next;
      i += 1;
    } else if (token === '--preset-json' && next) {
      args.presetJson = next;
      i += 1;
    } else if (token === '--help' || token === '-h') {
      args.help = true;
    } else {
      throw new Error(`Unknown argument: ${token}`);
    }
  }
  return args;
}

function usage() {
  return [
    'Usage: node scripts/evaluate-neuralnote-preset.mjs',
    '  --preset-json \'<json>\'',
    '  [--input-dir <Audio/mp3|audio/mp3>]',
    '  [--output-dir <audio/midi/preset-eval>]'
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

async function loadMidiClass() {
  const toneMidiModule = await import('@tonejs/midi');
  const toneMidiExports =
    toneMidiModule?.default && typeof toneMidiModule.default === 'object' ? toneMidiModule.default : toneMidiModule;
  const Midi = toneMidiExports?.Midi;
  if (typeof Midi !== 'function') {
    throw new Error('MIDI parser dependency is not available.');
  }
  return Midi;
}

function summarizeMidiBuffer(Midi, midiBuffer) {
  const midi = new Midi(midiBuffer);
  const notes = [];
  let totalVelocity = 0;
  let totalDuration = 0;
  let maxEnd = 0;

  midi.tracks.forEach((track) => {
    track.notes.forEach((note) => {
      const midiPitch = clamp(Math.round(Number(note.midi) || 0), 0, 127);
      const time = Math.max(0, Number(note.time) || 0);
      const duration = Math.max(0, Number(note.duration) || 0);
      const velocity = clamp(Number(note.velocity) || 0, 0, 1);
      notes.push({ midi: midiPitch, time, duration, velocity });
      totalVelocity += velocity;
      totalDuration += duration;
      maxEnd = Math.max(maxEnd, time + duration);
    });
  });

  const pitchSet = new Set(notes.map((note) => note.midi));
  const lowPitchNoiseCount = notes.filter((note) => note.midi <= 40).length;
  const shortNoteCount = notes.filter((note) => note.duration <= 0.07).length;

  return {
    noteCount: notes.length,
    durationSeconds: round(maxEnd, 4),
    meanNoteDurationSeconds: round(notes.length > 0 ? totalDuration / notes.length : 0, 4),
    meanVelocity: round(notes.length > 0 ? totalVelocity / notes.length : 0, 4),
    pitchSet: Array.from(pitchSet).sort((a, b) => a - b),
    lowPitchNoiseCount,
    shortNoteCount,
    notes
  };
}

function jaccardFromSets(leftSet, rightSet) {
  if (leftSet.size === 0 && rightSet.size === 0) return 1;
  let intersection = 0;
  leftSet.forEach((value) => {
    if (rightSet.has(value)) intersection += 1;
  });
  const union = leftSet.size + rightSet.size - intersection;
  if (union <= 0) return 0;
  return round(intersection / union, 6);
}

function buildOnsetKey(note) {
  return `${note.midi}@${Math.round(note.time / TIME_BUCKET_SECONDS)}`;
}

function buildOnsetDurationKey(note) {
  const onsetBucket = Math.round(note.time / TIME_BUCKET_SECONDS);
  const durationBucket = Math.max(1, Math.round(note.duration / DURATION_BUCKET_SECONDS));
  return `${note.midi}@${onsetBucket}:${durationBucket}`;
}

function compareMidiSummaries(legacy, neuralnote) {
  const legacyPitchSet = new Set(legacy.pitchSet);
  const neuralPitchSet = new Set(neuralnote.pitchSet);
  const pitchSetJaccard = jaccardFromSets(legacyPitchSet, neuralPitchSet);

  const legacyOnsetSet = new Set(legacy.notes.map((note) => buildOnsetKey(note)));
  const neuralOnsetSet = new Set(neuralnote.notes.map((note) => buildOnsetKey(note)));
  const onsetJaccard = jaccardFromSets(legacyOnsetSet, neuralOnsetSet);

  const legacyOnsetDurationSet = new Set(legacy.notes.map((note) => buildOnsetDurationKey(note)));
  const neuralOnsetDurationSet = new Set(neuralnote.notes.map((note) => buildOnsetDurationKey(note)));
  const onsetDurationJaccard = jaccardFromSets(legacyOnsetDurationSet, neuralOnsetDurationSet);

  const noteCountRatio =
    legacy.noteCount > 0
      ? Math.abs(neuralnote.noteCount - legacy.noteCount) / legacy.noteCount
      : neuralnote.noteCount > 0
        ? 1
        : 0;
  const durationRatio =
    legacy.durationSeconds > 0
      ? Math.abs(neuralnote.durationSeconds - legacy.durationSeconds) / legacy.durationSeconds
      : neuralnote.durationSeconds > 0
        ? 1
        : 0;

  const score = round(
    0.5 * onsetDurationJaccard +
      0.25 * onsetJaccard +
      0.15 * pitchSetJaccard +
      0.07 * (1 - clamp(noteCountRatio, 0, 1)) +
      0.03 * (1 - clamp(durationRatio, 0, 1)),
    6
  );

  return {
    score,
    pitchSetJaccard,
    onsetJaccard,
    onsetDurationJaccard,
    noteCountDelta: neuralnote.noteCount - legacy.noteCount,
    noteCountDeltaRatio: round(noteCountRatio, 6),
    durationDeltaSeconds: round(neuralnote.durationSeconds - legacy.durationSeconds, 6),
    durationDeltaRatio: round(durationRatio, 6),
    lowPitchNoiseDelta: neuralnote.lowPitchNoiseCount - legacy.lowPitchNoiseCount,
    shortNoteDelta: neuralnote.shortNoteCount - legacy.shortNoteCount
  };
}

function parsePresetJson(rawValue) {
  const source = normalizeText(rawValue);
  if (!source) {
    throw new Error('Missing --preset-json argument.');
  }
  let parsed;
  try {
    parsed = JSON.parse(source);
  } catch (error) {
    throw new Error(`Invalid --preset-json value: ${error instanceof Error ? error.message : String(error)}`);
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('--preset-json must be a JSON object.');
  }
  return parsed;
}

function resolveCliBaseName(baseName) {
  return process.platform === 'win32' ? `${baseName}.exe` : baseName;
}

function resolveOnnxRuntimeSubdir() {
  return process.platform === 'win32' ? 'windows-x64' : 'linux-x64';
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    process.stdout.write(`${usage()}\n`);
    return;
  }

  const preset = parsePresetJson(args.presetJson);
  const inputDir = await findInputDirectory(args.inputDir);
  const outputRoot = args.outputDir ? path.resolve(args.outputDir) : path.resolve(PROJECT_ROOT, 'audio/midi/preset-eval');

  await fs.mkdir(outputRoot, { recursive: true });

  const entries = await fs.readdir(inputDir, { withFileTypes: true });
  const mp3Files = entries
    .filter((entry) => entry.isFile() && path.extname(entry.name).toLowerCase() === '.mp3')
    .map((entry) => path.join(inputDir, entry.name))
    .sort((left, right) => left.localeCompare(right));

  if (mp3Files.length === 0) {
    process.stdout.write(`No MP3 files found in ${inputDir}\n`);
    return;
  }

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

  await legacyConverter.assertModelReady();
  await neuralnoteConverter.assertModelReady();

  const Midi = await loadMidiClass();

  const trackResults = [];
  process.stdout.write(`Input directory: ${inputDir}\n`);
  process.stdout.write(`Output directory: ${outputRoot}\n`);
  process.stdout.write(`Preset: ${JSON.stringify(preset)}\n`);

  for (let index = 0; index < mp3Files.length; index += 1) {
    const inputPath = mp3Files[index];
    const fileLabel = toProjectRelative(inputPath);
    const baseName = sanitizeBaseName(path.basename(inputPath)) || `track_${index + 1}`;
    const outputDir = path.join(outputRoot, baseName);
    const legacyMidiPath = path.join(outputDir, 'legacy.mid');
    const customMidiPath = path.join(outputDir, 'neuralnote-custom.mid');
    await fs.mkdir(outputDir, { recursive: true });

    process.stdout.write(`\n[${index + 1}/${mp3Files.length}] ${fileLabel}\n`);
    const sourceAudio = await fs.readFile(inputPath);
    const ext = path.extname(inputPath);

    const legacyStart = performance.now();
    const legacyMidiBuffer = await legacyConverter.convertAudioBufferToMidiBuffer(sourceAudio, ext, {
      conversionPreset: 'balanced'
    });
    const legacyElapsedSeconds = round((performance.now() - legacyStart) / 1000, 3);
    await fs.writeFile(legacyMidiPath, legacyMidiBuffer);
    process.stdout.write(`  legacy: ${legacyElapsedSeconds}s -> ${toProjectRelative(legacyMidiPath)}\n`);

    const customStart = performance.now();
    const customMidiBuffer = await neuralnoteConverter.convertAudioBufferToMidiBuffer(sourceAudio, ext, {
      conversionPreset: 'balanced',
      neuralnotePreset: preset
    });
    const customElapsedSeconds = round((performance.now() - customStart) / 1000, 3);
    await fs.writeFile(customMidiPath, customMidiBuffer);
    process.stdout.write(`  custom: ${customElapsedSeconds}s -> ${toProjectRelative(customMidiPath)}\n`);

    const legacySummary = summarizeMidiBuffer(Midi, legacyMidiBuffer);
    const customSummary = summarizeMidiBuffer(Midi, customMidiBuffer);
    const metrics = compareMidiSummaries(legacySummary, customSummary);
    process.stdout.write(
      `  metrics: score=${metrics.score} noteDelta=${metrics.noteCountDelta} onsetDurJaccard=${metrics.onsetDurationJaccard}\n`
    );

    trackResults.push({
      inputPath,
      legacyMidiPath,
      customMidiPath,
      timings: {
        legacySeconds: legacyElapsedSeconds,
        customSeconds: customElapsedSeconds
      },
      legacy: {
        noteCount: legacySummary.noteCount,
        durationSeconds: legacySummary.durationSeconds
      },
      custom: {
        noteCount: customSummary.noteCount,
        durationSeconds: customSummary.durationSeconds
      },
      metrics
    });
  }

  const aggregate = trackResults.reduce(
    (acc, row) => {
      acc.avgScore += row.metrics.score;
      acc.avgOnsetDurationJaccard += row.metrics.onsetDurationJaccard;
      acc.avgAbsNoteCountDelta += Math.abs(row.metrics.noteCountDelta);
      acc.totalLegacySeconds += row.timings.legacySeconds;
      acc.totalCustomSeconds += row.timings.customSeconds;
      return acc;
    },
    {
      avgScore: 0,
      avgOnsetDurationJaccard: 0,
      avgAbsNoteCountDelta: 0,
      totalLegacySeconds: 0,
      totalCustomSeconds: 0
    }
  );

  const count = Math.max(1, trackResults.length);
  const summary = {
    generatedAt: new Date().toISOString(),
    inputDir,
    outputDir: outputRoot,
    preset,
    aggregate: {
      avgScore: round(aggregate.avgScore / count, 6),
      avgOnsetDurationJaccard: round(aggregate.avgOnsetDurationJaccard / count, 6),
      avgAbsNoteCountDelta: round(aggregate.avgAbsNoteCountDelta / count, 3),
      totalLegacySeconds: round(aggregate.totalLegacySeconds, 3),
      totalCustomSeconds: round(aggregate.totalCustomSeconds, 3)
    },
    tracks: trackResults
  };

  const summaryPath = path.join(outputRoot, 'summary.json');
  await fs.writeFile(summaryPath, `${JSON.stringify(summary, null, 2)}\n`, 'utf8');
  process.stdout.write('\nDone.\n');
  process.stdout.write(`Summary: ${toProjectRelative(summaryPath)}\n`);
  process.stdout.write(
    `Aggregate -> avgScore=${summary.aggregate.avgScore}, avgAbsNoteCountDelta=${summary.aggregate.avgAbsNoteCountDelta}, avgOnsetDurationJaccard=${summary.aggregate.avgOnsetDurationJaccard}\n`
  );
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.stderr.write(`${usage()}\n`);
  process.exitCode = 1;
});
