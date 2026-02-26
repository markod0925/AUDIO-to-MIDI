#!/usr/bin/env node
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { performance } from 'node:perf_hooks';
import { createAudioToMidiConverter as createLegacyConverter } from '../src/index.mjs';
import { createAudioToMidiConverter as createNeuralNoteConverter } from '../src/neuralnote.mjs';

const DEFAULT_MAX_CASES = 18;
const TIME_BUCKET_SECONDS = 0.05;
const DURATION_BUCKET_SECONDS = 0.05;

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function round(value, decimals = 4) {
  if (!Number.isFinite(value)) return 0;
  const scale = 10 ** Math.max(0, Math.min(9, Math.floor(decimals)));
  return Math.round(value * scale) / scale;
}

function parseNumber(rawValue, label) {
  const parsed = Number(rawValue);
  if (!Number.isFinite(parsed)) {
    throw new Error(`Invalid value for ${label}. Expected a finite number.`);
  }
  return parsed;
}

function parseInteger(rawValue, label) {
  return Math.round(parseNumber(rawValue, label));
}

function normalizeText(value) {
  return String(value || '').trim();
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const next = argv[i + 1];
    if (token === '--input' && next) {
      args.input = next;
      i += 1;
    } else if (token === '--output-dir' && next) {
      args.outputDir = next;
      i += 1;
    } else if (token === '--max-cases' && next) {
      args.maxCases = parseInteger(next, '--max-cases');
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
    } else if (token === '--save-all-midis') {
      args.saveAllMidis = true;
    } else if (token === '--seed' && next) {
      args.seed = parseInteger(next, '--seed');
      i += 1;
    }
  }
  return args;
}

function usage() {
  return [
    'Usage: node tools/audio-midi-converter/scripts/ab-compare-neuralnote.mjs',
    '  --input <track.wav|mp3|ogg>',
    '  [--output-dir <dir>]',
    '  [--max-cases <int>]',
    '  [--seed <int>]',
    '  [--model-dir <path>]',
    '  [--cli-bin <path>]',
    '  [--onnx-lib-dir <path>]',
    '  [--diag]',
    '  [--save-all-midis]'
  ].join('\n');
}

function createRng(initialSeed = 1337) {
  let state = (initialSeed >>> 0) || 1;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function pick(values, rand) {
  return values[Math.floor(rand() * values.length)];
}

function buildPresetCases(maxCases, seed) {
  const rand = createRng(seed);
  const anchorCases = [
    {
      id: 'balanced-default',
      preset: {}
    },
    {
      id: 'legacyish-tight',
      preset: {
        noteSensitivity: 0.645,
        splitSensitivity: 0.69,
        minNoteDurationMs: 28,
        melodiaTrick: false,
        minPitchHz: 55,
        maxPitchHz: 3000,
        energyTolerance: 11
      }
    },
    {
      id: 'legacyish-looser',
      preset: {
        noteSensitivity: 0.58,
        splitSensitivity: 0.62,
        minNoteDurationMs: 20,
        melodiaTrick: false,
        minPitchHz: 40,
        maxPitchHz: 3000,
        energyTolerance: 13
      }
    },
    {
      id: 'legacyish-melodia',
      preset: {
        noteSensitivity: 0.7,
        splitSensitivity: 0.72,
        minNoteDurationMs: 24,
        melodiaTrick: true,
        minPitchHz: 55,
        maxPitchHz: 3000,
        energyTolerance: 9
      }
    },
    {
      id: 'guitar-clean',
      preset: {
        noteSensitivity: 0.8,
        splitSensitivity: 0.72,
        minNoteDurationMs: 20,
        melodiaTrick: false,
        minPitchHz: 175,
        maxPitchHz: 3000,
        energyTolerance: 7
      }
    },
    {
      id: 'guitar-clean-tight',
      preset: {
        noteSensitivity: 0.78,
        splitSensitivity: 0.76,
        minNoteDurationMs: 24,
        melodiaTrick: false,
        minPitchHz: 165,
        maxPitchHz: 3000,
        energyTolerance: 7
      }
    }
  ];

  const cases = [...anchorCases];
  const seenKeys = new Set(anchorCases.map((entry) => JSON.stringify(entry.preset)));
  const safeMaxCases = Math.max(anchorCases.length, maxCases);

  while (cases.length < safeMaxCases) {
    const candidate = {
      noteSensitivity: round(clamp(0.72 + (rand() * 2 - 1) * 0.2, 0.05, 0.95), 4),
      splitSensitivity: round(clamp(0.72 + (rand() * 2 - 1) * 0.2, 0.05, 0.95), 4),
      minNoteDurationMs: Math.round(clamp(24 + (rand() * 2 - 1) * 16, 8, 80)),
      melodiaTrick: rand() >= 0.6,
      minPitchHz: pick([40, 55, 65, 82, 98, 110, 130, 146, 165, 175, 196, 220], rand),
      maxPitchHz: 3000,
      energyTolerance: pick([7, 9, 11, 13, 15], rand)
    };
    const key = JSON.stringify(candidate);
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    cases.push({
      id: `rand-${cases.length + 1}`,
      preset: candidate
    });
  }

  return cases.slice(0, safeMaxCases);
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
      notes.push({
        midi: midiPitch,
        time,
        duration,
        velocity
      });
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
    durationSeconds: round(maxEnd),
    meanNoteDurationSeconds: round(notes.length > 0 ? totalDuration / notes.length : 0),
    meanVelocity: round(notes.length > 0 ? totalVelocity / notes.length : 0),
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
  return round(intersection / union);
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
    noteCountDeltaRatio: round(noteCountRatio),
    durationDeltaSeconds: round(neuralnote.durationSeconds - legacy.durationSeconds),
    durationDeltaRatio: round(durationRatio),
    lowPitchNoiseDelta: neuralnote.lowPitchNoiseCount - legacy.lowPitchNoiseCount,
    shortNoteDelta: neuralnote.shortNoteCount - legacy.shortNoteCount
  };
}

function buildOutputDir(inputPath, explicitOutputDir) {
  if (explicitOutputDir) return path.resolve(explicitOutputDir);
  const stem = path.basename(inputPath).replace(/\.[^/.]+$/g, '').replace(/[^\w.-]+/g, '_');
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  return path.join(os.tmpdir(), `gh-neuralnote-ab-${stem}-${stamp}`);
}

function sanitizeCaseId(caseId) {
  return String(caseId || 'case')
    .trim()
    .replace(/[^\w.-]+/g, '_')
    .replace(/_+/g, '_');
}

function resolveCliBaseName(baseName) {
  return process.platform === 'win32' ? `${baseName}.exe` : baseName;
}

function resolveOnnxRuntimeSubdir() {
  return process.platform === 'win32' ? 'windows-x64' : 'linux-x64';
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.input) {
    throw new Error(usage());
  }

  const inputPath = path.resolve(args.input);
  const outputDir = buildOutputDir(inputPath, args.outputDir);
  const maxCases = Math.max(1, Math.min(200, Number.isFinite(args.maxCases) ? args.maxCases : DEFAULT_MAX_CASES));
  const seed = Number.isFinite(args.seed) ? args.seed : 1337;

  await fs.mkdir(outputDir, { recursive: true });

  const legacyConverter = createLegacyConverter({
    modelDir: args.modelDir ? path.resolve(args.modelDir) : path.resolve(process.cwd(), 'assets/models/basic-pitch'),
    modelDirLabel: args.modelDir || 'assets/models/basic-pitch'
  });

  const neuralnoteConverter = createNeuralNoteConverter({
    modelDir: args.modelDir ? path.resolve(args.modelDir) : path.resolve(process.cwd(), 'third_party/neuralnote_core/modeldata'),
    modelDirLabel: args.modelDir || 'third_party/neuralnote_core/modeldata',
    cliBinaryPath: args.cliBin
      ? path.resolve(args.cliBin)
      : path.resolve(process.cwd(), 'third_party/neuralnote_core/bin', resolveCliBaseName('nn_transcriber_cli')),
    onnxLibDir: args.onnxLibDir
      ? path.resolve(args.onnxLibDir)
      : path.resolve(process.cwd(), 'third_party/onnxruntime', resolveOnnxRuntimeSubdir(), 'lib')
  });

  const sourceAudio = await fs.readFile(inputPath);
  const Midi = await loadMidiClass();

  process.stdout.write(`Input: ${inputPath}\n`);
  process.stdout.write(`Output dir: ${outputDir}\n`);
  process.stdout.write('Converting legacy baseline...\n');

  const legacyStart = performance.now();
  const legacyMidiBuffer = await legacyConverter.convertAudioBufferToMidiBuffer(sourceAudio, path.extname(inputPath), {
    conversionPreset: 'balanced'
  });
  const legacyElapsedMs = performance.now() - legacyStart;

  const legacyMidiPath = path.join(outputDir, 'legacy.mid');
  await fs.writeFile(legacyMidiPath, legacyMidiBuffer);
  const legacySummary = summarizeMidiBuffer(Midi, legacyMidiBuffer);

  process.stdout.write(`Legacy: ${legacySummary.noteCount} notes, ${round(legacyElapsedMs / 1000, 2)}s\n`);

  const candidates = buildPresetCases(maxCases, seed);
  const results = [];
  let bestResult = null;
  let bestMidiBuffer = null;

  for (let index = 0; index < candidates.length; index += 1) {
    const presetCase = candidates[index];
    const label = `${index + 1}/${candidates.length} ${presetCase.id}`;
    process.stdout.write(`Testing ${label}...\n`);

    const started = performance.now();
    try {
      const diagnostics =
        args.diag === true
          ? {
              enabled: true,
              logger: (event, payload) => {
                process.stderr.write(`[diag:${presetCase.id}:${event}] ${JSON.stringify(payload)}\n`);
              }
            }
          : undefined;

      const neuralMidiBuffer = await neuralnoteConverter.convertAudioBufferToMidiBuffer(sourceAudio, path.extname(inputPath), {
        conversionPreset: 'balanced',
        neuralnotePreset: presetCase.preset,
        ...(diagnostics ? { diagnostics } : {})
      });

      const elapsedMs = performance.now() - started;
      const neuralSummary = summarizeMidiBuffer(Midi, neuralMidiBuffer);
      const comparison = compareMidiSummaries(legacySummary, neuralSummary);

      const resultEntry = {
        caseId: presetCase.id,
        elapsedSeconds: round(elapsedMs / 1000, 3),
        preset: presetCase.preset,
        metrics: comparison,
        neuralnote: {
          noteCount: neuralSummary.noteCount,
          durationSeconds: neuralSummary.durationSeconds,
          meanNoteDurationSeconds: neuralSummary.meanNoteDurationSeconds,
          meanVelocity: neuralSummary.meanVelocity,
          lowPitchNoiseCount: neuralSummary.lowPitchNoiseCount,
          shortNoteCount: neuralSummary.shortNoteCount,
          pitchSet: neuralSummary.pitchSet
        }
      };

      results.push(resultEntry);
      process.stdout.write(
        `  score=${comparison.score} noteDelta=${comparison.noteCountDelta} onsetDurJaccard=${comparison.onsetDurationJaccard}\n`
      );

      if (!bestResult || comparison.score > bestResult.metrics.score) {
        bestResult = resultEntry;
        bestMidiBuffer = neuralMidiBuffer;
      }

      if (args.saveAllMidis) {
        const fileName = `neuralnote-${sanitizeCaseId(presetCase.id)}.mid`;
        await fs.writeFile(path.join(outputDir, fileName), neuralMidiBuffer);
      }
    } catch (error) {
      const elapsedMs = performance.now() - started;
      const errorMessage = error instanceof Error && error.message ? error.message : String(error);
      const failedEntry = {
        caseId: presetCase.id,
        elapsedSeconds: round(elapsedMs / 1000, 3),
        preset: presetCase.preset,
        error: errorMessage
      };
      results.push(failedEntry);
      process.stdout.write(`  failed: ${errorMessage}\n`);
    }
  }

  const successful = results.filter((entry) => entry && typeof entry === 'object' && entry.metrics);
  successful.sort((a, b) => b.metrics.score - a.metrics.score);

  if (bestResult && bestMidiBuffer) {
    const bestMidiPath = path.join(outputDir, 'neuralnote-best.mid');
    await fs.writeFile(bestMidiPath, bestMidiBuffer);
  }

  const report = {
    inputPath,
    generatedAt: new Date().toISOString(),
    seed,
    maxCases,
    outputDir,
    legacy: {
      midiPath: legacyMidiPath,
      elapsedSeconds: round(legacyElapsedMs / 1000, 3),
      noteCount: legacySummary.noteCount,
      durationSeconds: legacySummary.durationSeconds,
      meanNoteDurationSeconds: legacySummary.meanNoteDurationSeconds,
      meanVelocity: legacySummary.meanVelocity,
      lowPitchNoiseCount: legacySummary.lowPitchNoiseCount,
      shortNoteCount: legacySummary.shortNoteCount,
      pitchSet: legacySummary.pitchSet
    },
    best: bestResult
      ? {
          ...bestResult,
          midiPath: path.join(outputDir, 'neuralnote-best.mid')
        }
      : null,
    results
  };

  const reportPath = path.join(outputDir, 'ab-report.json');
  await fs.writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');

  process.stdout.write(`\nReport: ${reportPath}\n`);
  if (successful.length > 0) {
    process.stdout.write('Top 5 cases:\n');
    successful.slice(0, 5).forEach((entry, idx) => {
      process.stdout.write(
        `  ${idx + 1}. ${entry.caseId} score=${entry.metrics.score} noteDelta=${entry.metrics.noteCountDelta} onsetDurJaccard=${entry.metrics.onsetDurationJaccard}\n`
      );
    });
  } else {
    process.stdout.write('No successful NeuralNote candidate.\n');
  }
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.stderr.write(`${usage()}\n`);
  process.exitCode = 1;
});
