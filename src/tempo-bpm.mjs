import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const TEMPO_BPM_MIN = 20;
const TEMPO_BPM_MAX = 300;
const DEFAULT_TIMEOUT_MS = 5 * 60 * 1000;
const TEMPO_MAP_MAX_POINTS = 4096;

const daemonState = {
  child: null,
  pythonBin: '',
  projectRoot: '',
  stdoutBuffer: '',
  stderrTail: '',
  nextRequestId: 1,
  pending: new Map()
};

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function normalizeText(value) {
  return String(value || '').trim();
}

function parseJsonFromStdout(stdoutText) {
  const lines = String(stdoutText || '')
    .split(/\r?\n/)
    .map((entry) => entry.trim())
    .filter(Boolean);
  if (lines.length === 0) {
    throw new Error('tempo-cnn did not produce any JSON output.');
  }

  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const line = lines[index];
    try {
      return JSON.parse(line);
    } catch {
      // Keep scanning backwards in case logs were printed before JSON.
    }
  }

  throw new Error(`Invalid JSON output from tempo-cnn helper: ${lines[lines.length - 1]}`);
}

function normalizeTempoMapEntries(rawTempoMap) {
  if (!Array.isArray(rawTempoMap)) return [];

  const parsed = [];
  for (const entry of rawTempoMap) {
    if (!entry || typeof entry !== 'object') continue;
    const rawTime = Number(entry.time ?? entry.timeSeconds ?? entry.seconds);
    const rawBpm = Number(entry.bpm);
    if (!Number.isFinite(rawTime) || rawTime < 0) continue;
    if (!Number.isFinite(rawBpm) || rawBpm <= 0) continue;
    parsed.push({
      timeSeconds: rawTime,
      bpm: clamp(rawBpm, TEMPO_BPM_MIN, TEMPO_BPM_MAX)
    });
  }

  if (parsed.length === 0) return [];

  parsed.sort((left, right) => left.timeSeconds - right.timeSeconds);

  const deduped = [];
  for (const point of parsed) {
    const last = deduped[deduped.length - 1];
    if (last && Math.abs(point.timeSeconds - last.timeSeconds) < 1e-6) {
      deduped[deduped.length - 1] = point;
      continue;
    }
    if (!last || Math.abs(point.bpm - last.bpm) >= 0.05 || point.timeSeconds - last.timeSeconds >= 0.2) {
      deduped.push(point);
    }
  }

  return deduped.slice(0, TEMPO_MAP_MAX_POINTS);
}

function parseTempoEstimatePayload(payload) {
  const rawBpm = Number(payload?.bpm);
  if (!Number.isFinite(rawBpm) || rawBpm <= 0) {
    throw new Error('tempo-cnn helper returned an invalid BPM value.');
  }
  return {
    bpm: clamp(rawBpm, TEMPO_BPM_MIN, TEMPO_BPM_MAX),
    tempoMap: normalizeTempoMapEntries(payload?.tempo_map ?? payload?.tempoMap)
  };
}

function resolveProjectRoot() {
  const currentFile = fileURLToPath(import.meta.url);
  return path.resolve(path.dirname(currentFile), '..');
}

function resolveTempoEstimatorScriptPath(projectRoot) {
  return path.join(projectRoot, 'scripts', 'estimate-bpm-tempo-cnn.py');
}

function toErrorMessage(error) {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === 'string') return error;
  return String(error);
}

function rejectAllPendingRequests(error) {
  const safeError = error instanceof Error ? error : new Error(toErrorMessage(error));
  for (const [, pending] of daemonState.pending) {
    clearTimeout(pending.timeout);
    pending.reject(safeError);
  }
  daemonState.pending.clear();
}

function resetDaemonState() {
  daemonState.child = null;
  daemonState.pythonBin = '';
  daemonState.projectRoot = '';
  daemonState.stdoutBuffer = '';
  daemonState.stderrTail = '';
}

function terminateTempoDaemon() {
  if (!daemonState.child) return;
  try {
    daemonState.child.kill('SIGTERM');
  } catch {
    // best effort
  }
  rejectAllPendingRequests(new Error('tempo-cnn daemon was terminated.'));
  resetDaemonState();
}

function handleDaemonResponse(payload) {
  const requestId = Number(payload?.id);
  if (!Number.isInteger(requestId)) return;

  const pending = daemonState.pending.get(requestId);
  if (!pending) return;

  daemonState.pending.delete(requestId);
  clearTimeout(pending.timeout);

  if (payload?.ok === false) {
    pending.reject(new Error(normalizeText(payload?.error) || 'tempo-cnn daemon request failed.'));
    return;
  }

  try {
    pending.resolve(parseTempoEstimatePayload(payload));
  } catch (error) {
    pending.reject(error instanceof Error ? error : new Error(toErrorMessage(error)));
  }
}

function handleDaemonStdoutChunk(chunk) {
  daemonState.stdoutBuffer += chunk.toString();

  let newlineIndex = daemonState.stdoutBuffer.indexOf('\n');
  while (newlineIndex >= 0) {
    const line = daemonState.stdoutBuffer.slice(0, newlineIndex).trim();
    daemonState.stdoutBuffer = daemonState.stdoutBuffer.slice(newlineIndex + 1);

    if (line) {
      let payload;
      try {
        payload = JSON.parse(line);
      } catch {
        // Ignore non-JSON lines to keep daemon robust against noisy deps.
        payload = null;
      }
      if (payload) {
        handleDaemonResponse(payload);
      }
    }

    newlineIndex = daemonState.stdoutBuffer.indexOf('\n');
  }
}

function ensureTempoDaemon(pythonBin, projectRoot) {
  if (
    daemonState.child &&
    !daemonState.child.killed &&
    daemonState.pythonBin === pythonBin &&
    daemonState.projectRoot === projectRoot
  ) {
    return daemonState.child;
  }

  terminateTempoDaemon();

  const helperScriptPath = resolveTempoEstimatorScriptPath(projectRoot);
  const child = spawn(pythonBin, [helperScriptPath, '--daemon'], {
    cwd: projectRoot,
    stdio: ['pipe', 'pipe', 'pipe']
  });

  daemonState.child = child;
  daemonState.pythonBin = pythonBin;
  daemonState.projectRoot = projectRoot;
  daemonState.stdoutBuffer = '';
  daemonState.stderrTail = '';

  child.stdout.on('data', (chunk) => {
    handleDaemonStdoutChunk(chunk);
  });

  child.stderr.on('data', (chunk) => {
    const nextChunk = chunk.toString();
    const combined = `${daemonState.stderrTail}${nextChunk}`;
    daemonState.stderrTail = combined.slice(-4000);
  });

  child.on('error', (error) => {
    rejectAllPendingRequests(new Error(`tempo-cnn daemon process error: ${toErrorMessage(error)}`));
    resetDaemonState();
  });

  child.on('close', (code, signal) => {
    const reason =
      normalizeText(daemonState.stderrTail) ||
      `tempo-cnn daemon exited (code=${String(code)}, signal=${String(signal)}).`;
    rejectAllPendingRequests(new Error(reason));
    resetDaemonState();
  });

  return child;
}

async function estimateTempoViaDaemon({
  sourcePath,
  model,
  interpolate,
  localTempo,
  pythonBin,
  timeoutMs,
  projectRoot
}) {
  const child = ensureTempoDaemon(pythonBin, projectRoot);
  if (!child || !child.stdin || !child.stdout) {
    throw new Error('Failed to initialize tempo-cnn daemon.');
  }

  return new Promise((resolve, reject) => {
    const requestId = daemonState.nextRequestId;
    daemonState.nextRequestId += 1;

    const timeout = setTimeout(() => {
      daemonState.pending.delete(requestId);
      reject(new Error(`tempo-cnn BPM estimation timed out after ${Math.round(timeoutMs / 1000)}s.`));
      terminateTempoDaemon();
    }, timeoutMs);

    daemonState.pending.set(requestId, { resolve, reject, timeout });

    const requestLine = `${JSON.stringify({
      id: requestId,
      input: sourcePath,
      model,
      interpolate,
      local_tempo: localTempo === true
    })}\n`;

    child.stdin.write(requestLine, (error) => {
      if (!error) return;

      const pending = daemonState.pending.get(requestId);
      if (!pending) return;
      daemonState.pending.delete(requestId);
      clearTimeout(pending.timeout);
      pending.reject(new Error(`Failed to write request to tempo-cnn daemon: ${toErrorMessage(error)}`));
    });
  });
}

async function estimateTempoViaOneShot({
  sourcePath,
  model,
  interpolate,
  localTempo,
  pythonBin,
  timeoutMs,
  projectRoot
}) {
  const helperScriptPath = resolveTempoEstimatorScriptPath(projectRoot);

  return new Promise((resolve, reject) => {
    const args = [helperScriptPath, '--input', sourcePath, '--model', model];
    if (interpolate) args.push('--interpolate');
    if (localTempo === true) args.push('--local-tempo');

    const child = spawn(pythonBin, args, {
      cwd: projectRoot,
      stdio: ['ignore', 'pipe', 'pipe']
    });

    let stdout = '';
    let stderr = '';
    let settled = false;
    const timeout = setTimeout(() => {
      child.kill('SIGTERM');
      finish(new Error(`tempo-cnn BPM estimation timed out after ${Math.round(timeoutMs / 1000)}s.`));
    }, timeoutMs);

    const finish = (error = null, bpm = null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      if (error) {
        reject(error);
        return;
      }
      resolve(bpm);
    };

    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString();
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });

    child.on('error', (error) => {
      finish(new Error(`Failed to start tempo-cnn helper (${pythonBin}): ${toErrorMessage(error)}`));
    });

    child.on('close', (code) => {
      if (code !== 0) {
        const details = normalizeText(stderr) || `tempo-cnn helper exited with code ${code}.`;
        finish(new Error(details));
        return;
      }

      let payload;
      try {
        payload = parseJsonFromStdout(stdout);
      } catch (error) {
        finish(error instanceof Error ? error : new Error(toErrorMessage(error)));
        return;
      }

      try {
        finish(null, parseTempoEstimatePayload(payload));
      } catch (error) {
        finish(error instanceof Error ? error : new Error(toErrorMessage(error)));
      }
    });
  });
}

export async function estimateTempoFromAudioFile(inputFilePath, options = {}) {
  const sourcePath = path.resolve(inputFilePath);
  const model = normalizeText(options.model || 'fcn') || 'fcn';
  const interpolate = options.interpolate !== false;
  const localTempo = options.localTempo === true;
  const pythonBin = normalizeText(options.pythonBin || process.env.TEMPO_CNN_PYTHON || 'python3') || 'python3';
  const timeoutMs = Number.isFinite(Number(options.timeoutMs))
    ? Math.max(1000, Math.round(Number(options.timeoutMs)))
    : DEFAULT_TIMEOUT_MS;
  const projectRoot = resolveProjectRoot();
  const useDaemon = options.useDaemon !== false && String(process.env.TEMPO_CNN_DAEMON ?? '1') !== '0';
  const allowFallback = options.allowFallback !== false;

  const requestParams = {
    sourcePath,
    model,
    interpolate,
    localTempo,
    pythonBin,
    timeoutMs,
    projectRoot
  };

  let daemonError = null;
  if (useDaemon) {
    try {
      return await estimateTempoViaDaemon(requestParams);
    } catch (error) {
      daemonError = error instanceof Error ? error : new Error(toErrorMessage(error));
      if (!allowFallback) {
        throw daemonError;
      }
    }
  }

  try {
    return await estimateTempoViaOneShot(requestParams);
  } catch (error) {
    const oneShotError = error instanceof Error ? error : new Error(toErrorMessage(error));
    if (!daemonError) throw oneShotError;
    throw new Error(
      `tempo-cnn daemon failed: ${daemonError.message}. Fallback one-shot failed: ${oneShotError.message}`
    );
  }
}

export async function estimateTempoBpmFromAudioFile(inputFilePath, options = {}) {
  const result = await estimateTempoFromAudioFile(inputFilePath, options);
  return result.bpm;
}

export function shutdownTempoBpmDaemon() {
  terminateTempoDaemon();
}

process.once('exit', () => {
  terminateTempoDaemon();
});
