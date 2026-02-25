const EPSILON = 1e-9;
const DEFAULT_MIN_BPM = 40;
const DEFAULT_MAX_BPM = 200;
const DEFAULT_QUANTIZATION_STEP_BPM = 10;
const DEFAULT_DECIMALS = 1;

function toFiniteNumber(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function roundToDecimals(value, decimals = DEFAULT_DECIMALS) {
  const safeDecimals = Math.max(0, Math.min(9, Math.floor(toFiniteNumber(decimals, DEFAULT_DECIMALS))));
  const scale = 10 ** safeDecimals;
  return Math.round(toFiniteNumber(value, 0) * scale) / scale;
}

function normalizeQuantizationOptions(options = {}) {
  const minBpm = toFiniteNumber(options.minBpm, DEFAULT_MIN_BPM);
  const maxBpm = toFiniteNumber(options.maxBpm, DEFAULT_MAX_BPM);
  const stepBpm = Math.abs(toFiniteNumber(options.stepBpm, DEFAULT_QUANTIZATION_STEP_BPM));
  const decimals = Math.max(0, Math.min(9, Math.floor(toFiniteNumber(options.decimals, DEFAULT_DECIMALS))));

  if (!Number.isFinite(minBpm) || !Number.isFinite(maxBpm) || maxBpm <= minBpm) {
    throw new Error('Invalid tempo quantization range: maxBpm must be greater than minBpm.');
  }
  if (!Number.isFinite(stepBpm) || stepBpm <= EPSILON) {
    throw new Error('Invalid tempo quantization step: stepBpm must be > 0.');
  }

  return {
    minBpm,
    maxBpm,
    stepBpm,
    decimals
  };
}

function parseTempoMapEntry(entry) {
  if (!entry || typeof entry !== 'object') return null;
  const rawTime = toFiniteNumber(entry.timeSeconds ?? entry.time ?? entry.seconds ?? entry.t, NaN);
  const rawBpm = toFiniteNumber(entry.bpm ?? entry.tempo ?? entry.value, NaN);
  if (!Number.isFinite(rawTime) || rawTime < 0) return null;
  if (!Number.isFinite(rawBpm) || rawBpm <= 0) return null;
  return {
    timeSeconds: rawTime,
    bpm: rawBpm
  };
}

function computeMean(values) {
  if (!Array.isArray(values) || values.length === 0) return 0;
  return values.reduce((sum, value) => sum + toFiniteNumber(value, 0), 0) / values.length;
}

function computeStd(values, meanValue) {
  if (!Array.isArray(values) || values.length === 0) return 0;
  const variance =
    values.reduce((sum, value) => {
      const delta = toFiniteNumber(value, 0) - meanValue;
      return sum + delta * delta;
    }, 0) / values.length;
  return Math.sqrt(Math.max(0, variance));
}

export function quantizeTempoBpm(rawBpm, options = {}) {
  const settings = normalizeQuantizationOptions(options);
  const clamped = clamp(toFiniteNumber(rawBpm, settings.minBpm), settings.minBpm, settings.maxBpm);
  const quantized = Math.round(clamped / settings.stepBpm) * settings.stepBpm;
  return roundToDecimals(clamp(quantized, settings.minBpm, settings.maxBpm), settings.decimals);
}

export function quantizeTempoMap(rawTempoMap, options = {}) {
  const settings = normalizeQuantizationOptions(options);
  if (!Array.isArray(rawTempoMap) || rawTempoMap.length === 0) return [];

  const parsed = rawTempoMap.map((entry) => parseTempoMapEntry(entry)).filter(Boolean);
  if (parsed.length === 0) return [];
  parsed.sort((left, right) => left.timeSeconds - right.timeSeconds);

  const quantized = [];
  for (const point of parsed) {
    const mapped = {
      timeSeconds: roundToDecimals(point.timeSeconds, 6),
      bpm: quantizeTempoBpm(point.bpm, settings)
    };
    const last = quantized[quantized.length - 1];
    if (last && Math.abs(last.timeSeconds - mapped.timeSeconds) < 1e-6) {
      quantized[quantized.length - 1] = mapped;
      continue;
    }
    if (last && Math.abs(last.bpm - mapped.bpm) < EPSILON) {
      continue;
    }
    quantized.push(mapped);
  }

  if (quantized.length > 0 && quantized[0].timeSeconds > 0) {
    quantized.unshift({
      timeSeconds: 0,
      bpm: quantized[0].bpm
    });
  }

  return quantized;
}

export function quantizeTempoEstimate(tempoEstimate, options = {}) {
  const settings = normalizeQuantizationOptions(options);
  const quantizedTempoMap = quantizeTempoMap(tempoEstimate?.tempoMap, settings);
  const baseBpm =
    quantizedTempoMap.length > 0
      ? quantizedTempoMap[0].bpm
      : quantizeTempoBpm(toFiniteNumber(tempoEstimate?.bpm, 120), settings);

  return {
    bpm: baseBpm,
    tempoMap: quantizedTempoMap
  };
}

export function preferGlobalTempoBpmWhenConsistent(tempoEstimate, options = {}) {
  const stdMultiplier = Math.max(0, toFiniteNumber(options.stdMultiplier, 3));
  const minVariablePoints = Math.max(1, Math.floor(toFiniteNumber(options.minVariablePoints, 3)));

  const globalBpm = toFiniteNumber(tempoEstimate?.bpm, NaN);
  const parsedTempoMap = Array.isArray(tempoEstimate?.tempoMap)
    ? tempoEstimate.tempoMap.map((entry) => parseTempoMapEntry(entry)).filter(Boolean)
    : [];
  const variableBpms = parsedTempoMap.map((entry) => entry.bpm);

  const variableMeanBpm = computeMean(variableBpms);
  const variableStdBpm = computeStd(variableBpms, variableMeanBpm);
  const lowerBound = variableMeanBpm - stdMultiplier * variableStdBpm;
  const upperBound = variableMeanBpm + stdMultiplier * variableStdBpm;

  const canEvaluateConsistency = Number.isFinite(globalBpm) && variableBpms.length >= minVariablePoints;
  const withinRange =
    canEvaluateConsistency && globalBpm >= lowerBound - EPSILON && globalBpm <= upperBound + EPSILON;
  const preferGlobal = withinRange || !Array.isArray(tempoEstimate?.tempoMap) || parsedTempoMap.length === 0;

  return {
    selectedEstimate: preferGlobal
      ? {
          bpm: Number.isFinite(globalBpm) ? globalBpm : variableMeanBpm,
          tempoMap: []
        }
      : {
          bpm: Number.isFinite(globalBpm) ? globalBpm : variableMeanBpm,
          tempoMap: parsedTempoMap
        },
    strategy: preferGlobal ? 'global' : 'variable',
    stats: {
      globalBpm: Number.isFinite(globalBpm) ? globalBpm : null,
      variableMeanBpm: Number.isFinite(variableMeanBpm) ? variableMeanBpm : null,
      variableStdBpm: Number.isFinite(variableStdBpm) ? variableStdBpm : null,
      lowerBound: Number.isFinite(lowerBound) ? lowerBound : null,
      upperBound: Number.isFinite(upperBound) ? upperBound : null,
      variablePointCount: variableBpms.length
    }
  };
}
