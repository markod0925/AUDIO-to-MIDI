#!/usr/bin/env node
import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { estimateTempoBpmFromAudioFile } from '../src/tempo-bpm.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const UI_ROOT = path.join(PROJECT_ROOT, 'ui', 'audio-diagnostics');
const MP3_DIR_CANDIDATES = ['Audio/mp3', 'audio/mp3'];
const MIDI_DIR_CANDIDATES = ['Audio/midi', 'audio/midi'];
const MIDI_VARIANTS = ['legacy', 'neuralnote', 'cli'];

const midiCache = new Map();
const tempoCache = new Map();
let midiClassPromise = null;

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

function json(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store, no-cache, must-revalidate',
    Pragma: 'no-cache',
    Expires: '0'
  });
  res.end(body);
}

function text(res, statusCode, body) {
  res.writeHead(statusCode, {
    'Content-Type': 'text/plain; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store, no-cache, must-revalidate',
    Pragma: 'no-cache',
    Expires: '0'
  });
  res.end(body);
}

function toErrorMessage(error) {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === 'string') return error;
  return String(error);
}

async function existsAsDirectory(targetPath) {
  try {
    const stats = await fs.stat(targetPath);
    return stats.isDirectory();
  } catch {
    return false;
  }
}

async function existsAsFile(targetPath) {
  try {
    const stats = await fs.stat(targetPath);
    return stats.isFile();
  } catch {
    return false;
  }
}

async function resolveExistingDirectory(candidates) {
  for (const candidate of candidates) {
    const resolved = path.resolve(PROJECT_ROOT, candidate);
    if (await existsAsDirectory(resolved)) return resolved;
  }
  return null;
}

async function resolveMidiFile(baseName, variantDir) {
  const midPath = path.join(variantDir, `${baseName}.mid`);
  if (await existsAsFile(midPath)) return midPath;
  const midiPath = path.join(variantDir, `${baseName}.midi`);
  if (await existsAsFile(midiPath)) return midiPath;
  return null;
}

async function discoverSongs() {
  const mp3Dir = await resolveExistingDirectory(MP3_DIR_CANDIDATES);
  const midiRoot = await resolveExistingDirectory(MIDI_DIR_CANDIDATES);

  if (!mp3Dir || !midiRoot) {
    return {
      songs: [],
      mp3Dir,
      midiRoot
    };
  }

  const mp3Entries = await fs.readdir(mp3Dir, { withFileTypes: true });
  const songs = [];
  const usedIds = new Set();

  for (const entry of mp3Entries) {
    if (!entry.isFile()) continue;
    if (path.extname(entry.name).toLowerCase() !== '.mp3') continue;

    const originalBaseName = path.basename(entry.name, path.extname(entry.name));
    const sanitizedBaseName = sanitizeBaseName(originalBaseName);
    if (!sanitizedBaseName) continue;

    const midiByVariant = {};
    let complete = true;
    for (const variant of MIDI_VARIANTS) {
      const variantDir = path.join(midiRoot, variant);
      const midiPath = await resolveMidiFile(sanitizedBaseName, variantDir);
      if (!midiPath) {
        complete = false;
        break;
      }
      midiByVariant[variant] = midiPath;
    }

    if (!complete) continue;

    let id = sanitizedBaseName;
    let suffix = 2;
    while (usedIds.has(id)) {
      id = `${sanitizedBaseName}_${suffix}`;
      suffix += 1;
    }
    usedIds.add(id);

    songs.push({
      id,
      title: originalBaseName,
      mp3Path: path.join(mp3Dir, entry.name),
      midiByVariant
    });
  }

  songs.sort((left, right) => left.title.localeCompare(right.title));
  return { songs, mp3Dir, midiRoot };
}

function parseMidiBuffer(midiBuffer, Midi) {
  const parsed = new Midi(midiBuffer);
  const notes = [];
  let durationSeconds = 0;

  for (const track of parsed.tracks) {
    for (const note of track.notes) {
      const midi = Math.max(0, Math.min(127, Math.round(Number(note.midi) || 0)));
      const time = Math.max(0, Number(note.time) || 0);
      const duration = Math.max(0, Number(note.duration) || 0);
      const velocity = Math.max(0, Math.min(1, Number(note.velocity) || 0));
      const end = time + duration;
      if (end > durationSeconds) durationSeconds = end;
      notes.push({ midi, time, duration, velocity });
    }
  }

  notes.sort((left, right) => left.time - right.time || left.midi - right.midi);
  const bpm = Number(parsed.header?.tempos?.[0]?.bpm);
  return {
    notes,
    durationSeconds,
    bpm: Number.isFinite(bpm) ? bpm : null,
    noteCount: notes.length
  };
}

async function getMidiTrackData(filePath) {
  const cached = midiCache.get(filePath);
  if (cached) return cached;

  const Midi = await getMidiClass();
  const buffer = await fs.readFile(filePath);
  const parsed = parseMidiBuffer(buffer, Midi);
  midiCache.set(filePath, parsed);
  return parsed;
}

function parsePort(rawValue) {
  const parsed = Number(rawValue);
  if (!Number.isInteger(parsed) || parsed <= 0 || parsed > 65535) return 4173;
  return parsed;
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const next = argv[i + 1];
    if (token === '--port' && next) {
      args.port = parsePort(next);
      i += 1;
      continue;
    }
    if (token === '--help' || token === '-h') {
      args.help = true;
      continue;
    }
    throw new Error(`Unknown argument: ${token}`);
  }
  return args;
}

function usage() {
  return ['Usage: node scripts/run-audio-diagnostics-ui.mjs [--port <number>]'].join('\n');
}

async function serveStaticFile(reqPath, res) {
  const relative = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
  const resolvedPath = path.resolve(UI_ROOT, relative);
  const basePrefix = `${UI_ROOT}${path.sep}`;
  if (resolvedPath !== UI_ROOT && !resolvedPath.startsWith(basePrefix)) {
    text(res, 403, 'Forbidden');
    return;
  }

  let fileBuffer;
  try {
    fileBuffer = await fs.readFile(resolvedPath);
  } catch {
    text(res, 404, 'Not found');
    return;
  }

  const ext = path.extname(resolvedPath).toLowerCase();
  const type =
    ext === '.html'
      ? 'text/html; charset=utf-8'
      : ext === '.css'
        ? 'text/css; charset=utf-8'
        : ext === '.js'
          ? 'text/javascript; charset=utf-8'
          : ext === '.json'
            ? 'application/json; charset=utf-8'
            : 'application/octet-stream';

  res.writeHead(200, {
    'Content-Type': type,
    'Content-Length': fileBuffer.byteLength,
    'Cache-Control': 'no-store, no-cache, must-revalidate',
    Pragma: 'no-cache',
    Expires: '0'
  });
  res.end(fileBuffer);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    process.stdout.write(`${usage()}\n`);
    return;
  }

  const port = args.port || parsePort(process.env.UI_PORT || '4173');
  const server = http.createServer(async (req, res) => {
    try {
      const method = String(req.method || 'GET').toUpperCase();
      const url = new URL(req.url || '/', `http://${req.headers.host || `localhost:${port}`}`);
      const pathname = url.pathname;

      if (method !== 'GET') {
        text(res, 405, 'Method Not Allowed');
        return;
      }

      if (pathname === '/api/songs') {
        const catalog = await discoverSongs();
        json(res, 200, {
          songs: catalog.songs.map((song) => ({
            id: song.id,
            title: song.title
          })),
          directories: {
            mp3: catalog.mp3Dir,
            midi: catalog.midiRoot
          }
        });
        return;
      }

      if (pathname === '/api/song') {
        const songId = normalizeText(url.searchParams.get('id'));
        if (!songId) {
          json(res, 400, { error: 'Missing id query parameter.' });
          return;
        }

        const catalog = await discoverSongs();
        const song = catalog.songs.find((entry) => entry.id === songId);
        if (!song) {
          json(res, 404, { error: `Song '${songId}' not found.` });
          return;
        }

        const [legacy, neuralnote, cli] = await Promise.all([
          getMidiTrackData(song.midiByVariant.legacy),
          getMidiTrackData(song.midiByVariant.neuralnote),
          getMidiTrackData(song.midiByVariant.cli)
        ]);

        json(res, 200, {
          id: song.id,
          title: song.title,
          mp3AudioUrl: `/api/audio?id=${encodeURIComponent(song.id)}`,
          midiTracks: {
            legacy,
            neuralnote,
            cli
          }
        });
        return;
      }

      if (pathname === '/api/audio') {
        const songId = normalizeText(url.searchParams.get('id'));
        if (!songId) {
          json(res, 400, { error: 'Missing id query parameter.' });
          return;
        }

        const catalog = await discoverSongs();
        const song = catalog.songs.find((entry) => entry.id === songId);
        if (!song) {
          json(res, 404, { error: `Song '${songId}' not found.` });
          return;
        }

        const audioBuffer = await fs.readFile(song.mp3Path);
        res.writeHead(200, {
          'Content-Type': 'audio/mpeg',
          'Content-Length': audioBuffer.byteLength
        });
        res.end(audioBuffer);
        return;
      }

      if (pathname === '/api/tempo-bpm') {
        const songId = normalizeText(url.searchParams.get('id'));
        if (!songId) {
          json(res, 400, { error: 'Missing id query parameter.' });
          return;
        }

        const catalog = await discoverSongs();
        const song = catalog.songs.find((entry) => entry.id === songId);
        if (!song) {
          json(res, 404, { error: `Song '${songId}' not found.` });
          return;
        }

        const cacheKey = song.mp3Path;
        let bpm = tempoCache.get(cacheKey);
        if (!Number.isFinite(bpm)) {
          bpm = await estimateTempoBpmFromAudioFile(song.mp3Path);
          tempoCache.set(cacheKey, bpm);
        }
        json(res, 200, { bpm });
        return;
      }

      if (pathname === '/health') {
        json(res, 200, { ok: true });
        return;
      }

      await serveStaticFile(pathname, res);
    } catch (error) {
      json(res, 500, {
        error: toErrorMessage(error)
      });
    }
  });

  server.listen(port, () => {
    process.stdout.write(`Audio diagnostics UI: http://localhost:${port}\n`);
    process.stdout.write('Expected inputs: audio/mp3 + audio/midi/{legacy,neuralnote,cli}\n');
  });
}

main().catch((error) => {
  process.stderr.write(`${toErrorMessage(error)}\n`);
  process.exitCode = 1;
});
async function getMidiClass() {
  if (midiClassPromise) return midiClassPromise;
  midiClassPromise = (async () => {
    const moduleValue = await import('@tonejs/midi');
    const exportsValue =
      moduleValue?.default && typeof moduleValue.default === 'object' ? moduleValue.default : moduleValue;
    const Midi = exportsValue?.Midi;
    if (typeof Midi !== 'function') {
      throw new Error('Package @tonejs/midi does not expose a Midi constructor.');
    }
    return Midi;
  })();
  return midiClassPromise;
}
