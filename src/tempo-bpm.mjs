import {
  estimateTempoFromAudioFile as estimateTempoFromAudioFileLegacy,
  estimateTempoBpmFromAudioFile as estimateTempoBpmFromAudioFileLegacy,
  shutdownTempoBpmDaemon as shutdownTempoBpmDaemonLegacy
} from './tempo-bpm-legacy.mjs';
import {
  estimateTempoFromAudioFile as estimateTempoFromAudioFileOnnx,
  estimateTempoBpmFromAudioFile as estimateTempoBpmFromAudioFileOnnx,
  shutdownTempoBpmDaemon as shutdownTempoBpmDaemonOnnx
} from './tempo-bpm-onnx.mjs';

function normalizeText(value) {
  return String(value || '').trim();
}

function normalizeTempoBackend(value) {
  const normalized = normalizeText(value).toLowerCase();
  if (!normalized) return 'onnx';

  if (normalized === 'onnx' || normalized === 'cpp') return 'onnx';
  if (normalized === 'legacy' || normalized === 'python' || normalized === 'tensorflow' || normalized === 'tf') {
    return 'legacy';
  }

  throw new Error(`Unsupported tempo backend "${normalized}". Use "onnx" or "legacy".`);
}

function resolveTempoBackend(options = {}) {
  const requested = options.backend ?? process.env.TEMPO_CNN_BACKEND ?? 'onnx';
  return normalizeTempoBackend(requested);
}

export async function estimateTempoFromAudioFile(inputFilePath, options = {}) {
  const backend = resolveTempoBackend(options);
  if (backend === 'legacy') {
    return estimateTempoFromAudioFileLegacy(inputFilePath, options);
  }
  return estimateTempoFromAudioFileOnnx(inputFilePath, options);
}

export async function estimateTempoBpmFromAudioFile(inputFilePath, options = {}) {
  const backend = resolveTempoBackend(options);
  if (backend === 'legacy') {
    return estimateTempoBpmFromAudioFileLegacy(inputFilePath, options);
  }
  return estimateTempoBpmFromAudioFileOnnx(inputFilePath, options);
}

export function shutdownTempoBpmDaemon() {
  shutdownTempoBpmDaemonLegacy();
  shutdownTempoBpmDaemonOnnx();
}

export { normalizeTempoBackend, resolveTempoBackend };
