import fs from 'node:fs/promises';

const EPSILON = 1e-12;
const DEFAULT_TARGET_SAMPLE_RATE = 22050;
const DEFAULT_NPERSEG = 4096;
const DEFAULT_NOVERLAP = 2048;
const DEFAULT_NFFT = 4096;
const DEFAULT_MIN_FREQUENCY_HZ = 0;
const DEFAULT_SYNC_STRATEGY = 'none';
const DEFAULT_SYNC_HARMONIC_COUNT = 8;
const DEFAULT_SYNC_MAX_LAG_SECONDS = 2.5;
const DEFAULT_SYNC_FRAME_SIZE = 2048;
const DEFAULT_SYNC_HOP_SIZE = 512;
const DEFAULT_TRIM_SILENCE_FOR_DURATION = true;
const DEFAULT_SILENCE_THRESHOLD = 1e-4;

function toFiniteNumber(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function toPositiveInteger(value, fallback, label) {
  const parsed = value === undefined || value === null ? fallback : Number(value);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new Error(`Invalid ${label}: expected a positive integer.`);
  }
  return parsed;
}

function toNonNegativeInteger(value, fallback, label) {
  const parsed = value === undefined || value === null ? fallback : Number(value);
  if (!Number.isInteger(parsed) || parsed < 0) {
    throw new Error(`Invalid ${label}: expected a non-negative integer.`);
  }
  return parsed;
}

function isPowerOfTwo(value) {
  if (!Number.isSafeInteger(value) || value <= 0) return false;
  const asBigInt = BigInt(value);
  return (asBigInt & (asBigInt - 1n)) === 0n;
}

function normalizeWelchOptions(options = {}) {
  const sampleRate = toPositiveInteger(
    options.sampleRate,
    DEFAULT_TARGET_SAMPLE_RATE,
    '--welch-sample-rate'
  );
  const nperseg = toPositiveInteger(options.nperseg, DEFAULT_NPERSEG, '--welch-nperseg');
  const noverlap = toNonNegativeInteger(options.noverlap, DEFAULT_NOVERLAP, '--welch-overlap');
  const nfft = toPositiveInteger(options.nfft, DEFAULT_NFFT, '--welch-nfft');

  if (noverlap >= nperseg) {
    throw new Error('--welch-overlap must be < --welch-nperseg.');
  }
  if (nfft < nperseg) {
    throw new Error('--welch-nfft must be >= --welch-nperseg.');
  }
  if (!isPowerOfTwo(nfft)) {
    throw new Error('--welch-nfft must be a power of two for FFT computation.');
  }

  const minFrequencyHz = Math.max(
    DEFAULT_MIN_FREQUENCY_HZ,
    toFiniteNumber(options.minFrequencyHz ?? options.frequencyMinHz, DEFAULT_MIN_FREQUENCY_HZ)
  );
  const maxFrequencyFallback = sampleRate / 2;
  const maxFrequencyHz = Math.max(
    minFrequencyHz + EPSILON,
    toFiniteNumber(options.maxFrequencyHz ?? options.frequencyMaxHz, maxFrequencyFallback)
  );
  if (maxFrequencyHz <= minFrequencyHz) {
    throw new Error('Invalid frequency range: maxFrequencyHz must be greater than minFrequencyHz.');
  }

  const durationToleranceSeconds = Math.max(
    0,
    toFiniteNumber(options.durationToleranceSeconds, 0)
  );
  const forceDurationSecondsRaw = toFiniteNumber(options.forceDurationSeconds, 0);
  const forceDurationSeconds = forceDurationSecondsRaw > 0 ? forceDurationSecondsRaw : null;
  const requireDurationMatch = options.requireDurationMatch === true;
  const includeSpectra = options.includeSpectra !== false;
  const alignDuration = String(options.alignDuration || options.durationAlignment || 'trim')
    .trim()
    .toLowerCase();
  if (alignDuration !== 'trim' && alignDuration !== 'none') {
    throw new Error('Invalid alignDuration option. Use "trim" or "none".');
  }

  const trimSilenceForDuration = options.trimSilenceForDuration !== false;
  const silenceThreshold = Math.max(
    0,
    toFiniteNumber(options.silenceThreshold, DEFAULT_SILENCE_THRESHOLD)
  );

  const syncStrategy = String(options.syncStrategy || DEFAULT_SYNC_STRATEGY)
    .trim()
    .toLowerCase();
  if (syncStrategy !== 'none' && syncStrategy !== 'harmonic') {
    throw new Error('Invalid syncStrategy option. Use "none" or "harmonic".');
  }
  const syncHarmonicCount = toPositiveInteger(
    options.syncHarmonicCount,
    DEFAULT_SYNC_HARMONIC_COUNT,
    'syncHarmonicCount'
  );
  const syncMaxLagSeconds = Math.max(
    0,
    toFiniteNumber(options.syncMaxLagSeconds, DEFAULT_SYNC_MAX_LAG_SECONDS)
  );
  const syncFrameSize = toPositiveInteger(options.syncFrameSize, DEFAULT_SYNC_FRAME_SIZE, 'syncFrameSize');
  const syncHopSize = toPositiveInteger(options.syncHopSize, DEFAULT_SYNC_HOP_SIZE, 'syncHopSize');
  if (!isPowerOfTwo(syncFrameSize)) {
    throw new Error('syncFrameSize must be a power of two.');
  }
  if (syncHopSize > syncFrameSize) {
    throw new Error('syncHopSize must be <= syncFrameSize.');
  }

  return {
    sampleRate,
    nperseg,
    noverlap,
    nfft,
    minFrequencyHz,
    maxFrequencyHz,
    durationToleranceSeconds,
    forceDurationSeconds,
    requireDurationMatch,
    includeSpectra,
    alignDuration,
    trimSilenceForDuration,
    silenceThreshold,
    syncStrategy,
    syncHarmonicCount,
    syncMaxLagSeconds,
    syncFrameSize,
    syncHopSize
  };
}

function downmixToMono(audioBuffer) {
  const channels = Math.max(0, Number(audioBuffer?.numberOfChannels) || 0);
  const length = Math.max(0, Number(audioBuffer?.length) || 0);
  if (channels <= 0 || length <= 0) {
    throw new Error('Audio decode failed: empty signal.');
  }

  if (channels === 1) {
    return new Float32Array(audioBuffer.getChannelData(0));
  }

  const mono = new Float32Array(length);
  for (let ch = 0; ch < channels; ch += 1) {
    const channelData = audioBuffer.getChannelData(ch);
    for (let i = 0; i < length; i += 1) {
      mono[i] += channelData[i] / channels;
    }
  }
  return mono;
}

function resampleMonoSignal(samples, sourceSampleRate, targetSampleRate) {
  const inputLength = Math.max(0, Number(samples?.length) || 0);
  if (inputLength <= 0) return new Float32Array(0);

  const srcRate = Math.max(1, Math.round(toFiniteNumber(sourceSampleRate, targetSampleRate)));
  const dstRate = Math.max(1, Math.round(toFiniteNumber(targetSampleRate, srcRate)));
  if (srcRate === dstRate) return samples;

  const outputLength = Math.max(1, Math.round((inputLength * dstRate) / srcRate));
  const output = new Float32Array(outputLength);
  const lastInputIndex = inputLength - 1;

  for (let i = 0; i < outputLength; i += 1) {
    const sourcePosition = (i * srcRate) / dstRate;
    const left = Math.floor(sourcePosition);
    const right = Math.min(lastInputIndex, left + 1);
    const frac = sourcePosition - left;
    const leftSample = toFiniteNumber(samples[left], 0);
    const rightSample = toFiniteNumber(samples[right], 0);
    output[i] = leftSample + (rightSample - leftSample) * frac;
  }

  return output;
}

function analyzeSignalLevels(samples) {
  const length = Math.max(0, Number(samples?.length) || 0);
  if (length <= 0) {
    return { peak: 0, rms: 0 };
  }

  let peak = 0;
  let sumSquares = 0;
  for (let i = 0; i < length; i += 1) {
    const sample = toFiniteNumber(samples[i], 0);
    const magnitude = Math.abs(sample);
    if (magnitude > peak) peak = magnitude;
    sumSquares += sample * sample;
  }

  return {
    peak,
    rms: Math.sqrt(sumSquares / length)
  };
}

function trimSilenceEdges(samples, threshold) {
  const sampleCount = Math.max(0, Number(samples?.length) || 0);
  if (sampleCount <= 0) {
    return {
      samples: new Float32Array(1),
      trimmedLeadingSamples: 0,
      trimmedTrailingSamples: 0
    };
  }

  const safeThreshold = Math.max(0, toFiniteNumber(threshold, DEFAULT_SILENCE_THRESHOLD));
  let start = 0;
  while (start < sampleCount && Math.abs(toFiniteNumber(samples[start], 0)) <= safeThreshold) {
    start += 1;
  }

  if (start >= sampleCount) {
    return {
      samples: new Float32Array(1),
      trimmedLeadingSamples: sampleCount,
      trimmedTrailingSamples: 0
    };
  }

  let end = sampleCount - 1;
  while (end >= start && Math.abs(toFiniteNumber(samples[end], 0)) <= safeThreshold) {
    end -= 1;
  }

  return {
    samples: samples.subarray(start, end + 1),
    trimmedLeadingSamples: start,
    trimmedTrailingSamples: sampleCount - 1 - end
  };
}

function buildHannWindow(length) {
  if (length <= 0) return new Float64Array(0);
  if (length === 1) return new Float64Array([1]);
  const window = new Float64Array(length);
  const denominator = length - 1;
  for (let i = 0; i < length; i += 1) {
    window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / denominator);
  }
  return window;
}

function fftInPlaceRadix2(real, imag) {
  const n = real.length;
  if (n !== imag.length) {
    throw new Error('FFT input size mismatch.');
  }
  if (!isPowerOfTwo(n)) {
    throw new Error('FFT size must be a power of two.');
  }

  let j = 0;
  for (let i = 0; i < n; i += 1) {
    if (i < j) {
      const tr = real[i];
      const ti = imag[i];
      real[i] = real[j];
      imag[i] = imag[j];
      real[j] = tr;
      imag[j] = ti;
    }
    let bit = n >> 1;
    while (bit > 0 && (j & bit) !== 0) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const halfSize = size >> 1;
    const stepAngle = (-2 * Math.PI) / size;
    for (let start = 0; start < n; start += size) {
      for (let offset = 0; offset < halfSize; offset += 1) {
        const angle = stepAngle * offset;
        const cos = Math.cos(angle);
        const sin = Math.sin(angle);
        const evenIndex = start + offset;
        const oddIndex = evenIndex + halfSize;

        const oddReal = real[oddIndex];
        const oddImag = imag[oddIndex];
        const tempReal = oddReal * cos - oddImag * sin;
        const tempImag = oddReal * sin + oddImag * cos;

        real[oddIndex] = real[evenIndex] - tempReal;
        imag[oddIndex] = imag[evenIndex] - tempImag;
        real[evenIndex] += tempReal;
        imag[evenIndex] += tempImag;
      }
    }
  }
}

function computeWelchDensity(samples, fs, options) {
  const sampleCount = Math.max(0, Number(samples?.length) || 0);
  if (sampleCount <= 0) {
    throw new Error('Cannot compute Welch PSD on an empty signal.');
  }

  const nperseg = options.nperseg;
  const noverlap = options.noverlap;
  const nfft = options.nfft;
  const step = nperseg - noverlap;
  if (step <= 0) {
    throw new Error('Invalid Welch step size; --welch-overlap must be smaller than --welch-nperseg.');
  }

  const segmentCount = sampleCount <= nperseg ? 1 : 1 + Math.floor((sampleCount - nperseg) / step);
  const frequencyBinCount = Math.floor(nfft / 2) + 1;
  const window = buildHannWindow(nperseg);
  const windowPower = window.reduce((sum, value) => sum + value * value, 0);
  if (windowPower <= EPSILON) {
    throw new Error('Invalid Welch window power.');
  }

  const accumulatedPsd = new Float64Array(frequencyBinCount);
  const real = new Float64Array(nfft);
  const imag = new Float64Array(nfft);

  for (let segmentIndex = 0; segmentIndex < segmentCount; segmentIndex += 1) {
    const start = segmentIndex * step;
    real.fill(0);
    imag.fill(0);

    for (let i = 0; i < nperseg; i += 1) {
      const sourceIndex = start + i;
      const sample = sourceIndex < sampleCount ? toFiniteNumber(samples[sourceIndex], 0) : 0;
      real[i] = sample * window[i];
    }

    fftInPlaceRadix2(real, imag);

    for (let binIndex = 0; binIndex < frequencyBinCount; binIndex += 1) {
      const magnitudeSquared = real[binIndex] * real[binIndex] + imag[binIndex] * imag[binIndex];
      let density = magnitudeSquared / (fs * windowPower);
      if (binIndex > 0 && binIndex < frequencyBinCount - 1) {
        density *= 2;
      }
      accumulatedPsd[binIndex] += density;
    }
  }

  for (let i = 0; i < accumulatedPsd.length; i += 1) {
    accumulatedPsd[i] /= segmentCount;
  }

  const frequenciesHz = new Float64Array(frequencyBinCount);
  for (let i = 0; i < frequencyBinCount; i += 1) {
    frequenciesHz[i] = (i * fs) / nfft;
  }

  return {
    frequenciesHz,
    psd: accumulatedPsd,
    segmentCount
  };
}

function trimToSameLength(referenceSamples, renderedSamples) {
  const leftLength = Math.max(0, Number(referenceSamples?.length) || 0);
  const rightLength = Math.max(0, Number(renderedSamples?.length) || 0);
  const length = Math.max(1, Math.min(leftLength, rightLength));
  return {
    referenceSamples: referenceSamples.subarray(0, length),
    renderedSamples: renderedSamples.subarray(0, length),
    sampleCount: length
  };
}

function sliceSpectrumByFrequencyRange(frequenciesHz, referencePsd, renderedPsd, minFrequencyHz, maxFrequencyHz) {
  const indices = [];
  for (let i = 0; i < frequenciesHz.length; i += 1) {
    const frequency = frequenciesHz[i];
    if (frequency < minFrequencyHz || frequency > maxFrequencyHz) continue;
    indices.push(i);
  }

  if (indices.length === 0) {
    throw new Error(
      `Welch frequency range is empty for ${minFrequencyHz}..${maxFrequencyHz} Hz.`
    );
  }

  const slicedFrequencies = new Float64Array(indices.length);
  const slicedReferencePsd = new Float64Array(indices.length);
  const slicedRenderedPsd = new Float64Array(indices.length);
  for (let outIndex = 0; outIndex < indices.length; outIndex += 1) {
    const sourceIndex = indices[outIndex];
    slicedFrequencies[outIndex] = frequenciesHz[sourceIndex];
    slicedReferencePsd[outIndex] = referencePsd[sourceIndex];
    slicedRenderedPsd[outIndex] = renderedPsd[sourceIndex];
  }

  return {
    frequencyHz: slicedFrequencies,
    referencePsd: slicedReferencePsd,
    renderedPsd: slicedRenderedPsd
  };
}

function extractDominantFrequencies(frequenciesHz, psd, minFrequencyHz, maxFrequencyHz, count) {
  const candidates = [];
  for (let i = 0; i < frequenciesHz.length; i += 1) {
    const frequencyHz = toFiniteNumber(frequenciesHz[i], 0);
    if (frequencyHz < minFrequencyHz || frequencyHz > maxFrequencyHz) continue;
    candidates.push({
      frequencyHz,
      power: Math.max(0, toFiniteNumber(psd[i], 0))
    });
  }

  candidates.sort((left, right) => right.power - left.power);
  const selected = [];
  const minSeparationHz = 15;
  for (const candidate of candidates) {
    if (selected.some((entry) => Math.abs(entry - candidate.frequencyHz) < minSeparationHz)) continue;
    selected.push(candidate.frequencyHz);
    if (selected.length >= count) break;
  }

  return selected;
}

function buildHarmonicBins(dominantFrequenciesHz, sampleRate, frameSize, maxFrequencyHz) {
  const nyquist = sampleRate / 2;
  const upperLimit = Math.min(maxFrequencyHz, nyquist);
  const bins = new Set();
  for (const baseFrequency of dominantFrequenciesHz) {
    for (let harmonic = 1; harmonic <= 6; harmonic += 1) {
      const frequency = baseFrequency * harmonic;
      if (frequency > upperLimit + EPSILON) break;
      const bin = Math.round((frequency * frameSize) / sampleRate);
      if (bin <= 0 || bin >= frameSize / 2) continue;
      bins.add(bin);
    }
  }
  return Array.from(bins).sort((left, right) => left - right);
}

function buildHarmonicEnvelope(samples, harmonicBins, frameSize, hopSize) {
  if (!Array.isArray(harmonicBins) || harmonicBins.length === 0) {
    return new Float64Array([0]);
  }

  const sampleCount = Math.max(0, Number(samples?.length) || 0);
  const frameCount = sampleCount <= frameSize ? 1 : 1 + Math.floor((sampleCount - frameSize) / hopSize);
  const envelope = new Float64Array(Math.max(1, frameCount));
  const window = buildHannWindow(frameSize);
  const real = new Float64Array(frameSize);
  const imag = new Float64Array(frameSize);
  const maxValidBin = frameSize / 2 - 1;

  for (let frameIndex = 0; frameIndex < envelope.length; frameIndex += 1) {
    const start = frameIndex * hopSize;
    real.fill(0);
    imag.fill(0);

    for (let i = 0; i < frameSize; i += 1) {
      const sourceIndex = start + i;
      const sample = sourceIndex < sampleCount ? toFiniteNumber(samples[sourceIndex], 0) : 0;
      real[i] = sample * window[i];
    }

    fftInPlaceRadix2(real, imag);

    let energy = 0;
    for (const centerBin of harmonicBins) {
      const fromBin = Math.max(1, centerBin - 1);
      const toBin = Math.min(maxValidBin, centerBin + 1);
      for (let bin = fromBin; bin <= toBin; bin += 1) {
        energy += real[bin] * real[bin] + imag[bin] * imag[bin];
      }
    }

    envelope[frameIndex] = Math.log1p(Math.max(0, energy));
  }

  return envelope;
}

function normalizeSeries(values) {
  const output = new Float64Array(values.length);
  if (values.length === 0) return output;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    sum += toFiniteNumber(values[i], 0);
  }
  const mean = sum / values.length;
  let sumSquares = 0;
  for (let i = 0; i < values.length; i += 1) {
    const centered = toFiniteNumber(values[i], 0) - mean;
    output[i] = centered;
    sumSquares += centered * centered;
  }
  const std = Math.sqrt(sumSquares / values.length);
  if (std <= EPSILON) {
    output.fill(0);
    return output;
  }
  for (let i = 0; i < output.length; i += 1) {
    output[i] /= std;
  }
  return output;
}

function estimateLagByCorrelation(referenceSeries, renderedSeries, maxLagFrames) {
  const reference = normalizeSeries(referenceSeries);
  const rendered = normalizeSeries(renderedSeries);

  let bestLag = 0;
  let bestScore = -Infinity;
  for (let lag = -maxLagFrames; lag <= maxLagFrames; lag += 1) {
    const startReference = Math.max(0, -lag);
    const startRendered = Math.max(0, lag);
    const overlap = Math.min(reference.length - startReference, rendered.length - startRendered);
    if (overlap < 8) continue;

    let dot = 0;
    let refNorm = 0;
    let renNorm = 0;
    for (let i = 0; i < overlap; i += 1) {
      const refValue = reference[startReference + i];
      const renValue = rendered[startRendered + i];
      dot += refValue * renValue;
      refNorm += refValue * refValue;
      renNorm += renValue * renValue;
    }

    const score = dot / (Math.sqrt(refNorm * renNorm) + EPSILON);
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  return {
    lagFrames: bestLag,
    score: Number.isFinite(bestScore) ? bestScore : 0
  };
}

function shiftSamplesByLag(samples, lagSamples) {
  const safeLag = Math.round(toFiniteNumber(lagSamples, 0));
  if (safeLag === 0) return samples;

  if (safeLag > 0) {
    if (safeLag >= samples.length) return new Float32Array(1);
    return samples.subarray(safeLag);
  }

  const padding = new Float32Array(Math.abs(safeLag));
  const shifted = new Float32Array(padding.length + samples.length);
  shifted.set(samples, padding.length);
  return shifted;
}

function forceSamplesDuration(samples, targetSampleCount) {
  const target = Math.max(1, Math.round(toFiniteNumber(targetSampleCount, 1)));
  if (samples.length === target) return samples;
  if (samples.length > target) return samples.subarray(0, target);

  const output = new Float32Array(target);
  output.set(samples, 0);
  return output;
}

function synchronizeRenderedSamplesByHarmonicCorrelation(referenceSamples, renderedSamples, sampleRate, options) {
  const referenceWelch = computeWelchDensity(referenceSamples, sampleRate, options);
  const dominantFrequenciesHz = extractDominantFrequencies(
    referenceWelch.frequenciesHz,
    referenceWelch.psd,
    options.minFrequencyHz,
    options.maxFrequencyHz,
    options.syncHarmonicCount
  );
  const harmonicBins = buildHarmonicBins(
    dominantFrequenciesHz,
    sampleRate,
    options.syncFrameSize,
    options.maxFrequencyHz
  );
  if (harmonicBins.length === 0) {
    return {
      renderedSamples,
      lagSamples: 0,
      lagSeconds: 0,
      score: 0,
      dominantFrequenciesHz
    };
  }

  const referenceEnvelope = buildHarmonicEnvelope(
    referenceSamples,
    harmonicBins,
    options.syncFrameSize,
    options.syncHopSize
  );
  const renderedEnvelope = buildHarmonicEnvelope(
    renderedSamples,
    harmonicBins,
    options.syncFrameSize,
    options.syncHopSize
  );
  const maxLagFrames = Math.max(0, Math.round((options.syncMaxLagSeconds * sampleRate) / options.syncHopSize));
  const lagResult = estimateLagByCorrelation(referenceEnvelope, renderedEnvelope, maxLagFrames);
  const lagSamples = lagResult.lagFrames * options.syncHopSize;

  return {
    renderedSamples: shiftSamplesByLag(renderedSamples, lagSamples),
    lagSamples,
    lagSeconds: lagSamples / sampleRate,
    score: lagResult.score,
    dominantFrequenciesHz
  };
}

function findDominantFrequency(frequenciesHz, psd) {
  let bestIndex = 0;
  let bestValue = -Infinity;
  for (let i = 0; i < psd.length; i += 1) {
    const value = toFiniteNumber(psd[i], 0);
    if (value > bestValue) {
      bestValue = value;
      bestIndex = i;
    }
  }
  return {
    frequencyHz: toFiniteNumber(frequenciesHz[bestIndex], 0),
    powerDensity: Math.max(0, bestValue)
  };
}

function bandPower(psd, frequenciesHz, lowHz, highHz) {
  let sum = 0;
  for (let i = 0; i < psd.length; i += 1) {
    const frequency = frequenciesHz[i];
    if (frequency < lowHz || frequency >= highHz) continue;
    sum += Math.max(0, toFiniteNumber(psd[i], 0));
  }
  return sum;
}

function computeMetrics(referencePsd, renderedPsd, frequenciesHz) {
  const length = Math.min(referencePsd.length, renderedPsd.length);
  if (length <= 0) {
    throw new Error('Welch comparison requires non-empty PSD arrays.');
  }

  const referenceDb = new Float64Array(length);
  const renderedDb = new Float64Array(length);
  const dbDiff = new Float64Array(length);

  let maeDb = 0;
  let mseDb = 0;
  let maxAbsDb = 0;
  let dot = 0;
  let normReference = 0;
  let normRendered = 0;
  let convergenceNumerator = 0;
  let convergenceDenominator = 0;

  for (let i = 0; i < length; i += 1) {
    const refValue = Math.max(EPSILON, toFiniteNumber(referencePsd[i], EPSILON));
    const renderedValue = Math.max(EPSILON, toFiniteNumber(renderedPsd[i], EPSILON));

    dot += refValue * renderedValue;
    normReference += refValue * refValue;
    normRendered += renderedValue * renderedValue;

    const linearDiff = renderedValue - refValue;
    convergenceNumerator += linearDiff * linearDiff;
    convergenceDenominator += refValue * refValue;

    const refDb = 10 * Math.log10(refValue);
    const renDb = 10 * Math.log10(renderedValue);
    const diffDb = renDb - refDb;

    referenceDb[i] = refDb;
    renderedDb[i] = renDb;
    dbDiff[i] = diffDb;

    const absDb = Math.abs(diffDb);
    maeDb += absDb;
    mseDb += diffDb * diffDb;
    if (absDb > maxAbsDb) maxAbsDb = absDb;
  }

  const cosineSimilarity = dot / (Math.sqrt(normReference) * Math.sqrt(normRendered) + EPSILON);
  const rmseDb = Math.sqrt(mseDb / length);
  const nyquist = toFiniteNumber(frequenciesHz[frequenciesHz.length - 1], 0);
  const highBandUpper = Math.max(2000, Math.min(8000, nyquist + EPSILON));

  const lowRef = bandPower(referencePsd, frequenciesHz, 20, 250);
  const lowRen = bandPower(renderedPsd, frequenciesHz, 20, 250);
  const midRef = bandPower(referencePsd, frequenciesHz, 250, 2000);
  const midRen = bandPower(renderedPsd, frequenciesHz, 250, 2000);
  const highRef = bandPower(referencePsd, frequenciesHz, 2000, highBandUpper);
  const highRen = bandPower(renderedPsd, frequenciesHz, 2000, highBandUpper);

  return {
    cosineSimilarity: clamp(cosineSimilarity, -1, 1),
    maeDb: maeDb / length,
    rmseDb,
    maxAbsDb,
    spectralConvergence: Math.sqrt(convergenceNumerator / (convergenceDenominator + EPSILON)),
    bandEnergyDiffDb: {
      low_20_250: 10 * Math.log10((lowRen + EPSILON) / (lowRef + EPSILON)),
      mid_250_2000: 10 * Math.log10((midRen + EPSILON) / (midRef + EPSILON)),
      high_2000_8000: 10 * Math.log10((highRen + EPSILON) / (highRef + EPSILON))
    },
    referenceDb,
    renderedDb,
    dbDiff
  };
}

async function decodeAudioFileToMono(pathToAudioFile, targetSampleRate) {
  const [{ default: decodeAudio }, rawBytes] = await Promise.all([
    import('audio-decode'),
    fs.readFile(pathToAudioFile)
  ]);
  const decoded = await decodeAudio(rawBytes);
  const sourceSampleRate = Math.max(1, Number(decoded?.sampleRate) || targetSampleRate);
  const mono = downmixToMono(decoded);
  const resampled = resampleMonoSignal(mono, sourceSampleRate, targetSampleRate);
  const levels = analyzeSignalLevels(resampled);

  return {
    sourceSampleRate,
    resampledSampleRate: targetSampleRate,
    samples: resampled,
    levels,
    durationSeconds: resampled.length / targetSampleRate
  };
}

function toRoundedArray(values, digits = 8) {
  const scale = 10 ** Math.max(0, digits);
  return Array.from(values, (entry) => Math.round(toFiniteNumber(entry, 0) * scale) / scale);
}

export async function compareAudioFilesWelch(
  {
    referenceAudioPath,
    renderedAudioPath
  },
  options = {}
) {
  const normalizedOptions = normalizeWelchOptions(options);
  const sampleRate = normalizedOptions.sampleRate;

  const [reference, rendered] = await Promise.all([
    decodeAudioFileToMono(referenceAudioPath, sampleRate),
    decodeAudioFileToMono(renderedAudioPath, sampleRate)
  ]);
  const rawDuration = {
    referenceSeconds: reference.durationSeconds,
    renderedSeconds: rendered.durationSeconds
  };

  const trimmedReference = normalizedOptions.trimSilenceForDuration
    ? trimSilenceEdges(reference.samples, normalizedOptions.silenceThreshold)
    : {
        samples: reference.samples,
        trimmedLeadingSamples: 0,
        trimmedTrailingSamples: 0
      };
  const trimmedRendered = normalizedOptions.trimSilenceForDuration
    ? trimSilenceEdges(rendered.samples, normalizedOptions.silenceThreshold)
    : {
        samples: rendered.samples,
        trimmedLeadingSamples: 0,
        trimmedTrailingSamples: 0
      };

  let referenceSamplesForAnalysis = trimmedReference.samples;
  let renderedSamplesForAnalysis = trimmedRendered.samples;
  let syncMetadata = {
    strategy: 'none',
    lagSamples: 0,
    lagSeconds: 0,
    score: 0,
    dominantFrequenciesHz: []
  };
  let durationForceMetadata = {
    enabled: false,
    targetSampleCount: null,
    targetDurationSeconds: null
  };

  if (normalizedOptions.syncStrategy === 'harmonic') {
    const syncResult = synchronizeRenderedSamplesByHarmonicCorrelation(
      referenceSamplesForAnalysis,
      renderedSamplesForAnalysis,
      sampleRate,
      normalizedOptions
    );
    renderedSamplesForAnalysis = syncResult.renderedSamples;
    syncMetadata = {
      strategy: 'harmonic',
      lagSamples: syncResult.lagSamples,
      lagSeconds: syncResult.lagSeconds,
      score: syncResult.score,
      dominantFrequenciesHz: syncResult.dominantFrequenciesHz
    };
  }

  if (normalizedOptions.forceDurationSeconds !== null) {
    const targetSampleCount = Math.max(1, Math.round(normalizedOptions.forceDurationSeconds * sampleRate));
    renderedSamplesForAnalysis = forceSamplesDuration(renderedSamplesForAnalysis, targetSampleCount);
    durationForceMetadata = {
      enabled: true,
      targetSampleCount,
      targetDurationSeconds: targetSampleCount / sampleRate
    };
  }

  const effectiveReferenceDurationSeconds = referenceSamplesForAnalysis.length / sampleRate;
  const effectiveRenderedDurationSeconds = renderedSamplesForAnalysis.length / sampleRate;
  const durationDeltaSeconds = effectiveRenderedDurationSeconds - effectiveReferenceDurationSeconds;
  const durationMismatchSeconds = Math.abs(durationDeltaSeconds);
  const durationRatio = durationMismatchSeconds / Math.max(effectiveReferenceDurationSeconds, EPSILON);
  const durationMatch = durationMismatchSeconds <= normalizedOptions.durationToleranceSeconds;
  if (normalizedOptions.requireDurationMatch && !durationMatch) {
    throw new Error(
      `Duration mismatch ${durationMismatchSeconds.toFixed(4)}s exceeds tolerance `
        + `${normalizedOptions.durationToleranceSeconds.toFixed(4)}s.`
    );
  }

  const alignedSamples =
    normalizedOptions.alignDuration === 'trim'
      ? trimToSameLength(referenceSamplesForAnalysis, renderedSamplesForAnalysis)
      : {
          referenceSamples: referenceSamplesForAnalysis,
          renderedSamples: renderedSamplesForAnalysis,
          sampleCount: Math.min(referenceSamplesForAnalysis.length, renderedSamplesForAnalysis.length)
        };

  const referenceWelch = computeWelchDensity(alignedSamples.referenceSamples, sampleRate, normalizedOptions);
  const renderedWelch = computeWelchDensity(alignedSamples.renderedSamples, sampleRate, normalizedOptions);
  const slicedSpectrum = sliceSpectrumByFrequencyRange(
    referenceWelch.frequenciesHz,
    referenceWelch.psd,
    renderedWelch.psd,
    normalizedOptions.minFrequencyHz,
    normalizedOptions.maxFrequencyHz
  );
  const dominantReference = findDominantFrequency(slicedSpectrum.frequencyHz, slicedSpectrum.referencePsd);
  const dominantRendered = findDominantFrequency(slicedSpectrum.frequencyHz, slicedSpectrum.renderedPsd);
  const metrics = computeMetrics(slicedSpectrum.referencePsd, slicedSpectrum.renderedPsd, slicedSpectrum.frequencyHz);

  const result = {
    parameters: {
      method: 'welch',
      window: 'hann',
      scaling: 'density',
      sampleRate,
      nperseg: normalizedOptions.nperseg,
      noverlap: normalizedOptions.noverlap,
      nfft: normalizedOptions.nfft,
      minFrequencyHz: normalizedOptions.minFrequencyHz,
      maxFrequencyHz: normalizedOptions.maxFrequencyHz,
      durationToleranceSeconds: normalizedOptions.durationToleranceSeconds,
      alignDuration: normalizedOptions.alignDuration,
      syncStrategy: normalizedOptions.syncStrategy,
      syncHarmonicCount: normalizedOptions.syncHarmonicCount,
      syncMaxLagSeconds: normalizedOptions.syncMaxLagSeconds,
      trimSilenceForDuration: normalizedOptions.trimSilenceForDuration,
      silenceThreshold: normalizedOptions.silenceThreshold,
      forceDurationSeconds: normalizedOptions.forceDurationSeconds,
      segments: {
        reference: referenceWelch.segmentCount,
        rendered: renderedWelch.segmentCount
      },
      frequencyBins: slicedSpectrum.frequencyHz.length
    },
    reference: {
      sampleRateOriginal: reference.sourceSampleRate,
      sampleRateAnalyzed: reference.resampledSampleRate,
      sampleCountAnalyzed: reference.samples.length,
      sampleCountEffective: referenceSamplesForAnalysis.length,
      trimmedLeadingSamples: trimmedReference.trimmedLeadingSamples,
      trimmedTrailingSamples: trimmedReference.trimmedTrailingSamples,
      durationSecondsRaw: rawDuration.referenceSeconds,
      durationSeconds: effectiveReferenceDurationSeconds,
      peak: reference.levels.peak,
      rms: reference.levels.rms,
      dominantFrequencyHz: dominantReference.frequencyHz
    },
    rendered: {
      sampleRateOriginal: rendered.sourceSampleRate,
      sampleRateAnalyzed: rendered.resampledSampleRate,
      sampleCountAnalyzed: rendered.samples.length,
      sampleCountAligned: renderedSamplesForAnalysis.length,
      trimmedLeadingSamples: trimmedRendered.trimmedLeadingSamples,
      trimmedTrailingSamples: trimmedRendered.trimmedTrailingSamples,
      durationSecondsRaw: rawDuration.renderedSeconds,
      durationSeconds: effectiveRenderedDurationSeconds,
      peak: rendered.levels.peak,
      rms: rendered.levels.rms,
      dominantFrequencyHz: dominantRendered.frequencyHz
    },
    metrics: {
      cosineSimilarity: metrics.cosineSimilarity,
      maeDb: metrics.maeDb,
      rmseDb: metrics.rmseDb,
      maxAbsDb: metrics.maxAbsDb,
      spectralConvergence: metrics.spectralConvergence,
      durationDeltaSeconds,
      durationMismatchSeconds,
      durationRatio,
      durationMatch,
      rawDurationDeltaSeconds: rawDuration.renderedSeconds - rawDuration.referenceSeconds,
      rawDurationMismatchSeconds: Math.abs(rawDuration.renderedSeconds - rawDuration.referenceSeconds),
      syncStrategy: syncMetadata.strategy,
      syncLagSamples: syncMetadata.lagSamples,
      syncLagSeconds: syncMetadata.lagSeconds,
      syncScore: syncMetadata.score,
      syncDominantFrequenciesHz: toRoundedArray(syncMetadata.dominantFrequenciesHz, 6),
      durationForced: durationForceMetadata.enabled,
      durationForceTargetSeconds: durationForceMetadata.targetDurationSeconds,
      durationForceTargetSamples: durationForceMetadata.targetSampleCount,
      dominantFrequencyDeltaHz: dominantRendered.frequencyHz - dominantReference.frequencyHz,
      bandEnergyDiffDb: metrics.bandEnergyDiffDb
    }
  };

  if (normalizedOptions.includeSpectra) {
    result.spectra = {
      frequencyHz: toRoundedArray(slicedSpectrum.frequencyHz, 6),
      referencePsd: toRoundedArray(slicedSpectrum.referencePsd, 12),
      renderedPsd: toRoundedArray(slicedSpectrum.renderedPsd, 12),
      referenceDb: toRoundedArray(metrics.referenceDb, 6),
      renderedDb: toRoundedArray(metrics.renderedDb, 6),
      dbDiff: toRoundedArray(metrics.dbDiff, 6)
    };
  }

  return result;
}
