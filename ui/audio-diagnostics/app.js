const TRACK_KEYS = ['mp3', 'legacy', 'neuralnote', 'cli'];
const PLAYBACK_QUALITY = {
  DEFAULT: 'default',
  BEST: 'best'
};
const DEFAULT_MIDI_VOICE_CAP = 48;
const TRACK_LABELS = {
  mp3: 'MP3',
  legacy: 'Legacy MIDI',
  neuralnote: 'NeuralNote MIDI',
  cli: 'CLI MIDI'
};

const state = {
  audioContext: null,
  audioUnlocked: false,
  songs: [],
  currentSong: null,
  trackModels: new Map(),
  selectedTrack: 'mp3',
  isPlaying: false,
  transportOffsetSec: 0,
  transportStartCtxSec: 0,
  totalDurationSec: 0,
  rafId: null,
  peakUpdateAtMs: 0,
  isSeeking: false,
  playbackQuality: PLAYBACK_QUALITY.DEFAULT
};

const el = {
  songSelect: document.getElementById('song-select'),
  loadSong: document.getElementById('load-song'),
  status: document.getElementById('status'),
  statusBanner: document.getElementById('status-banner'),
  playToggle: document.getElementById('play-toggle'),
  stopBtn: document.getElementById('stop-btn'),
  testTone: document.getElementById('test-tone'),
  testMp3: document.getElementById('test-mp3'),
  positionSlider: document.getElementById('position-slider'),
  positionLabel: document.getElementById('position-label'),
  trackSelector: document.getElementById('track-selector'),
  playbackQuality: document.getElementById('playback-quality')
};

function setStatus(message, isError = false) {
  const text = String(message || '');
  const color = isError ? 'var(--danger)' : 'var(--accent-2)';

  if (el.status) {
    el.status.textContent = text;
    el.status.style.color = color;
  }
  if (el.statusBanner) {
    el.statusBanner.textContent = text;
    el.statusBanner.style.color = color;
    el.statusBanner.dataset.error = isError ? '1' : '0';
  }
}

function reportUiError(error) {
  const message = error?.message || String(error);
  console.error(error);
  setStatus(message, true);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function fmtTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function freqToNoteName(freq) {
  if (!Number.isFinite(freq) || freq <= 0) return '-';
  const midi = Math.round(69 + 12 * Math.log2(freq / 440));
  const names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  const note = names[((midi % 12) + 12) % 12];
  const octave = Math.floor(midi / 12) - 1;
  return `${note}${octave} (${midi})`;
}

function toMidiFrequency(midiNumber) {
  return 440 * 2 ** ((Number(midiNumber) - 69) / 12);
}

function getMidiVoiceCap() {
  return state.playbackQuality === PLAYBACK_QUALITY.BEST ? Number.POSITIVE_INFINITY : DEFAULT_MIDI_VOICE_CAP;
}

function disposeTrackModel(trackModel) {
  if (!trackModel) return;
  try {
    trackModel.stop();
  } catch {
    // best effort
  }
  try {
    trackModel.outputGain.disconnect();
    trackModel.analyser.disconnect();
    trackModel.sourceBus.disconnect();
  } catch {
    // best effort
  }
}

function clearAllTrackModels() {
  for (const trackModel of state.trackModels.values()) {
    disposeTrackModel(trackModel);
  }
  state.trackModels.clear();
}

function createBaseTrackModel(trackKey, durationSeconds, bpm, noteCount) {
  const audioContext = state.audioContext;
  const sourceBus = audioContext.createGain();
  sourceBus.gain.value = 1;

  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 2048;
  analyser.smoothingTimeConstant = 0.78;

  const outputGain = audioContext.createGain();
  outputGain.gain.value = trackKey === state.selectedTrack ? 1 : 0;

  // Keep analysis and audible path separate: analyser feeds diagnostics only,
  // while outputGain is the direct audio route.
  sourceBus.connect(analyser);
  sourceBus.connect(outputGain);
  outputGain.connect(audioContext.destination);

  const canvas = document.getElementById(`spec-${trackKey}`);
  const peaksContainer = document.getElementById(`peaks-${trackKey}`);
  const metaContainer = document.getElementById(`meta-${trackKey}`);
  const canvasCtx = canvas.getContext('2d', { alpha: false });
  canvasCtx.fillStyle = '#050b12';
  canvasCtx.fillRect(0, 0, canvas.width, canvas.height);

  return {
    trackKey,
    label: TRACK_LABELS[trackKey],
    sourceBus,
    analyser,
    outputGain,
    data: new Uint8Array(analyser.frequencyBinCount),
    floatData: new Float32Array(analyser.frequencyBinCount),
    activeNodes: [],
    durationSeconds: Number(durationSeconds) || 0,
    bpm,
    noteCount: Number(noteCount) || 0,
    canvas,
    canvasCtx,
    peaksContainer,
    metaContainer,
    start: () => {},
    stop: () => {}
  };
}

function createMp3TrackModel(audioBuffer) {
  const model = createBaseTrackModel('mp3', audioBuffer.duration, null, 0);
  model.audioBuffer = audioBuffer;

  const spawnSource = (offsetSec, whenSec) => {
    const offset = clamp(offsetSec, 0, model.audioBuffer.duration);
    const source = state.audioContext.createBufferSource();
    source.buffer = model.audioBuffer;
    source.connect(model.sourceBus);
    source.start(whenSec, offset);
    source.stop(whenSec + Math.max(0.05, model.audioBuffer.duration - offset + 0.02));
    model.activeNodes.push(source);
  };
  model.start = (offsetSec, whenSec) => {
    spawnSource(offsetSec, whenSec);
  };
  model.startAnalysis = (offsetSec, whenSec) => {
    spawnSource(offsetSec, whenSec);
  };

  model.stop = () => {
    for (const node of model.activeNodes) {
      try {
        node.stop();
      } catch {
        // already stopped
      }
      try {
        node.disconnect();
      } catch {
        // already disconnected
      }
    }
    model.activeNodes = [];
  };

  return model;
}

function createMidiTrackModel(trackKey, midiTrackData) {
  const notes = Array.isArray(midiTrackData?.notes) ? midiTrackData.notes : [];
  const model = createBaseTrackModel(
    trackKey,
    Number(midiTrackData?.durationSeconds) || 0,
    Number.isFinite(Number(midiTrackData?.bpm)) ? Number(midiTrackData.bpm) : null,
    Number(midiTrackData?.noteCount) || notes.length
  );

  model.notes = notes
    .map((note) => ({
      midi: Number(note?.midi),
      time: Number(note?.time),
      duration: Number(note?.duration),
      velocity: Number(note?.velocity)
    }))
    .filter(
      (note) =>
        Number.isFinite(note.midi) &&
        Number.isFinite(note.time) &&
        Number.isFinite(note.duration) &&
        note.duration > 0 &&
        note.midi >= 0 &&
        note.midi <= 127
    )
    .sort((left, right) => left.time - right.time);
  model.activeVoices = [];
  model.schedulerTimer = null;
  model.scheduleIndex = 0;
  model.scheduleOffsetSec = 0;
  model.scheduleWhenSec = 0;
  model.scheduleAheadSec = 1.25;
  model.scheduleTickMs = 60;

  function findScheduleStartIndex(offsetSec) {
    let low = 0;
    let high = model.notes.length;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      const note = model.notes[mid];
      if (note.time + note.duration <= offsetSec) {
        low = mid + 1;
      } else {
        high = mid;
      }
    }
    return low;
  }

  function pruneFinishedVoices(nowSec) {
    if (model.activeVoices.length === 0) return;
    const keep = [];
    for (const voice of model.activeVoices) {
      if (voice.endAt <= nowSec - 0.03) {
        try {
          voice.osc.disconnect();
          voice.amp.disconnect();
        } catch {
          // best effort
        }
      } else {
        keep.push(voice);
      }
    }
    model.activeVoices = keep;
  }

  function enforceVoiceCap() {
    const cap = getMidiVoiceCap();
    if (!Number.isFinite(cap) || cap <= 0) return;
    while (model.activeVoices.length > cap) {
      const voice = model.activeVoices.shift();
      if (!voice) break;
      try {
        voice.osc.stop();
      } catch {
        // already stopped
      }
      try {
        voice.osc.disconnect();
        voice.amp.disconnect();
      } catch {
        // best effort
      }
    }
  }

  function scheduleChunk() {
    const now = state.audioContext.currentTime;
    const elapsed = Math.max(0, now - model.scheduleWhenSec);
    const playhead = model.scheduleOffsetSec + elapsed;
    const windowStart = Math.max(model.scheduleOffsetSec, playhead - 0.03);
    const windowEnd = playhead + model.scheduleAheadSec;

    pruneFinishedVoices(now);

    while (model.scheduleIndex < model.notes.length) {
      const note = model.notes[model.scheduleIndex];
      const noteStart = Math.max(0, note.time);
      const noteDuration = Math.max(0, note.duration);
      const noteEnd = noteStart + noteDuration;

      if (noteStart > windowEnd) break;
      model.scheduleIndex += 1;

      if (noteEnd <= windowStart) continue;

      const effectiveStart = Math.max(noteStart, model.scheduleOffsetSec);
      const playDuration = noteEnd - effectiveStart;
      if (playDuration <= 0.005) continue;

      const startAt = model.scheduleWhenSec + (effectiveStart - model.scheduleOffsetSec);
      const velocity = clamp(note.velocity || 0.5, 0.02, 1);
      const frequency = toMidiFrequency(note.midi);
      if (!Number.isFinite(frequency) || frequency <= 0) continue;
      const cap = getMidiVoiceCap();
      if (Number.isFinite(cap) && model.activeVoices.length >= cap) continue;

      const osc = state.audioContext.createOscillator();
      const amp = state.audioContext.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(frequency, startAt);

      const peak = 0.15 * velocity;
      const attack = Math.min(0.03, playDuration * 0.25);
      const release = Math.min(0.08, Math.max(0.02, playDuration * 0.25));
      const sustainAt = Math.max(startAt + attack, startAt + playDuration - release);
      const endAt = startAt + playDuration;

      amp.gain.setValueAtTime(0, startAt);
      amp.gain.linearRampToValueAtTime(peak, startAt + attack);
      amp.gain.setValueAtTime(peak, sustainAt);
      amp.gain.linearRampToValueAtTime(0.0001, endAt);

      osc.connect(amp);
      amp.connect(model.sourceBus);
      osc.start(startAt);
      osc.stop(endAt + 0.01);
      model.activeVoices.push({ osc, amp, endAt: endAt + 0.01 });
      enforceVoiceCap();
    }

    if (playhead >= model.durationSeconds + 0.2 || model.scheduleIndex >= model.notes.length) {
      pruneFinishedVoices(now + model.scheduleAheadSec + 0.2);
      if (model.schedulerTimer) {
        clearInterval(model.schedulerTimer);
        model.schedulerTimer = null;
      }
    }
  }

  model.start = (offsetSec, whenSec) => {
    const offset = Math.max(0, Number(offsetSec) || 0);
    model.scheduleOffsetSec = offset;
    model.scheduleWhenSec = Math.max(whenSec, state.audioContext.currentTime + 0.005);
    model.scheduleIndex = findScheduleStartIndex(offset);

    if (model.schedulerTimer) {
      clearInterval(model.schedulerTimer);
      model.schedulerTimer = null;
    }

    scheduleChunk();
    model.schedulerTimer = setInterval(scheduleChunk, model.scheduleTickMs);
  };

  model.stop = () => {
    if (model.schedulerTimer) {
      clearInterval(model.schedulerTimer);
      model.schedulerTimer = null;
    }

    for (const node of model.activeNodes) {
      try {
        if (typeof node.stop === 'function') node.stop();
      } catch {
        // already stopped
      }
      try {
        node.disconnect();
      } catch {
        // already disconnected
      }
    }
    model.activeNodes = [];

    for (const voice of model.activeVoices) {
      try {
        voice.osc.stop();
      } catch {
        // already stopped
      }
      try {
        voice.osc.disconnect();
        voice.amp.disconnect();
      } catch {
        // already disconnected
      }
    }
    model.activeVoices = [];
  };

  return model;
}

function renderTrackMeta(trackModel, extra = {}) {
  const bpmText = Number.isFinite(trackModel.bpm)
    ? `${trackModel.bpm.toFixed(2)} BPM`
    : extra.bpmPending
      ? 'BPM: calcolo tempo-cnn in corso...'
      : 'BPM: n/d';
  const tempoSource = normalizeText(extra.tempoSource || trackModel.tempoSource);
  const tempoMapPoints = Number.isFinite(Number(extra.tempoMapPoints ?? trackModel.tempoMapPoints))
    ? Number(extra.tempoMapPoints ?? trackModel.tempoMapPoints)
    : null;

  const details = [
    `Durata: ${fmtTime(trackModel.durationSeconds)}`,
    `BPM: ${bpmText}`,
    trackModel.trackKey === 'mp3' && tempoSource ? `Sorgente BPM: ${tempoSource}` : '',
    trackModel.trackKey === 'mp3' && Number.isInteger(tempoMapPoints) && tempoMapPoints >= 0
      ? `Punti tempo-map: ${tempoMapPoints}`
      : '',
    trackModel.trackKey === 'mp3' ? '' : `Eventi MIDI: ${trackModel.noteCount}`
  ]
    .filter(Boolean)
    .join(' | ');

  trackModel.metaContainer.textContent = details;
}

function setSelectedTrack(trackKey) {
  state.selectedTrack = trackKey;
  const now = state.audioContext ? state.audioContext.currentTime : 0;

  for (const model of state.trackModels.values()) {
    const target = model.trackKey === trackKey ? 1 : 0;
    model.outputGain.gain.cancelScheduledValues(now);
    model.outputGain.gain.setValueAtTime(model.outputGain.gain.value, now);
    model.outputGain.gain.linearRampToValueAtTime(target, now + 0.03);
  }

  for (const button of el.trackSelector.querySelectorAll('button[data-track]')) {
    button.classList.toggle('active', button.dataset.track === trackKey);
  }
  for (const card of document.querySelectorAll('.track-card')) {
    card.classList.toggle('active', card.dataset.track === trackKey);
  }
}

function getCurrentPositionSec() {
  if (!state.isPlaying || !state.audioContext) return clamp(state.transportOffsetSec, 0, state.totalDurationSec);
  const now = state.audioContext.currentTime;
  return clamp(now - state.transportStartCtxSec, 0, state.totalDurationSec);
}

function stopPlayback() {
  for (const model of state.trackModels.values()) {
    model.stop();
  }
}

function startPlaybackFromOffset(offsetSec) {
  if (!state.audioContext) return;
  if (state.trackModels.size === 0) {
    setStatus('Nessuna traccia caricata. Premi "Carica brano".', true);
    return;
  }
  const offset = clamp(offsetSec, 0, state.totalDurationSec);
  const when = state.audioContext.currentTime + 0.035;

  stopPlayback();
  const activeModel = state.trackModels.get(state.selectedTrack);
  if (!activeModel) {
    setStatus(`Traccia '${state.selectedTrack}' non disponibile.`, true);
    return;
  }

  // Start every track in sync so each analyser sees real signal.
  // Audible output remains controlled by setSelectedTrack() gains.
  for (const model of state.trackModels.values()) {
    if (model.trackKey === 'mp3' && model !== activeModel && typeof model.startAnalysis === 'function') {
      model.startAnalysis(offset, when);
      continue;
    }
    model.start(offset, when);
  }
  setSelectedTrack(state.selectedTrack);

  state.transportOffsetSec = offset;
  state.transportStartCtxSec = when - offset;
  state.isPlaying = true;
  el.playToggle.textContent = 'Pause';
}

function unlockAudioContextIfNeeded() {
  if (!state.audioContext || state.audioUnlocked) return;
  const source = state.audioContext.createBufferSource();
  source.buffer = state.audioContext.createBuffer(1, 1, state.audioContext.sampleRate);
  const gain = state.audioContext.createGain();
  gain.gain.value = 0;
  source.connect(gain);
  gain.connect(state.audioContext.destination);
  source.start();
  source.stop(state.audioContext.currentTime + 0.001);
  source.onended = () => {
    try {
      source.disconnect();
      gain.disconnect();
    } catch {
      // best effort
    }
  };
  state.audioUnlocked = true;
}

async function ensureAudioContextRunning() {
  ensureAudioContext();
  if (!state.audioContext) throw new Error('AudioContext non disponibile.');

  if (state.audioContext.state !== 'running') {
    await state.audioContext.resume();
  }

  unlockAudioContextIfNeeded();

  if (state.audioContext.state !== 'running') {
    await state.audioContext.resume();
  }

  if (state.audioContext.state !== 'running') {
    throw new Error(`Audio non attivo (state=${state.audioContext.state}). Verifica output/mute del browser.`);
  }
}

async function playTestTone() {
  await ensureAudioContextRunning();
  if (!state.audioContext) return;

  const now = state.audioContext.currentTime + 0.02;
  const osc = state.audioContext.createOscillator();
  const amp = state.audioContext.createGain();
  osc.type = 'sine';
  osc.frequency.setValueAtTime(440, now);
  amp.gain.setValueAtTime(0, now);
  amp.gain.linearRampToValueAtTime(0.09, now + 0.02);
  amp.gain.linearRampToValueAtTime(0.0001, now + 0.24);
  osc.connect(amp);
  amp.connect(state.audioContext.destination);
  osc.start(now);
  osc.stop(now + 0.26);
  setStatus('Test audio: dovresti sentire un tono breve a 440Hz.');
}

async function playMp3Probe() {
  await ensureAudioContextRunning();
  const mp3Track = state.trackModels.get('mp3');
  if (!mp3Track || !mp3Track.audioBuffer) {
    throw new Error("MP3 non caricato. Premi 'Carica brano'.");
  }
  if (!Number.isFinite(mp3Track.audioBuffer.duration) || mp3Track.audioBuffer.duration <= 0) {
    throw new Error('Buffer MP3 non valido o vuoto.');
  }

  const source = state.audioContext.createBufferSource();
  const gain = state.audioContext.createGain();
  gain.gain.value = 0.22;
  source.buffer = mp3Track.audioBuffer;
  source.connect(gain);
  gain.connect(state.audioContext.destination);

  const currentPos = clamp(getCurrentPositionSec(), 0, mp3Track.audioBuffer.duration);
  const maxOffset = Math.max(0, mp3Track.audioBuffer.duration - 0.15);
  const offset = clamp(currentPos, 0, maxOffset);
  const duration = Math.max(0.12, Math.min(1.2, mp3Track.audioBuffer.duration - offset));
  const when = state.audioContext.currentTime + 0.02;

  source.start(when, offset, duration);
  source.stop(when + duration + 0.02);
  source.onended = () => {
    try {
      source.disconnect();
      gain.disconnect();
    } catch {
      // best effort
    }
  };

  setStatus(`Test MP3: avvio clip @${fmtTime(offset)} (${duration.toFixed(2)}s).`);
}

async function togglePlayPause() {
  await ensureAudioContextRunning();

  if (!state.isPlaying) {
    startPlaybackFromOffset(state.transportOffsetSec);
    if (state.isPlaying) setStatus(`Riproduzione: ${TRACK_LABELS[state.selectedTrack]}.`);
    return;
  }

  state.transportOffsetSec = getCurrentPositionSec();
  state.isPlaying = false;
  stopPlayback();
  el.playToggle.textContent = 'Play';
  setStatus('In pausa.');
}

function stopToStart() {
  state.isPlaying = false;
  state.transportOffsetSec = 0;
  stopPlayback();
  el.playToggle.textContent = 'Play';
}

function updateTransportUi(positionSec) {
  const current = clamp(positionSec, 0, state.totalDurationSec);
  if (!state.isSeeking) {
    const ratio = state.totalDurationSec > 0 ? current / state.totalDurationSec : 0;
    el.positionSlider.value = String(clamp(ratio, 0, 1));
  }
  el.positionLabel.textContent = `${fmtTime(current)} / ${fmtTime(state.totalDurationSec)}`;
}

function drawSpectrogramColumn(trackModel) {
  const { canvas, canvasCtx, data } = trackModel;
  const w = canvas.width;
  const h = canvas.height;

  canvasCtx.drawImage(canvas, -1, 0);

  for (let y = 0; y < h; y += 1) {
    const normY = 1 - y / (h - 1);
    const bin = Math.floor(normY * (data.length - 1));
    const v = data[bin] / 255;

    const r = Math.floor(20 + v * 210);
    const g = Math.floor(14 + v * 170);
    const b = Math.floor(38 + (1 - v) * 90);

    canvasCtx.fillStyle = `rgb(${r}, ${g}, ${b})`;
    canvasCtx.fillRect(w - 1, y, 1, 1);
  }
}

function computeTopPeaks(trackModel, limit = 10) {
  const { floatData, analyser } = trackModel;
  const nyquist = state.audioContext.sampleRate / 2;
  const peaks = [];

  for (let i = 2; i < floatData.length - 2; i += 1) {
    const db = floatData[i];
    if (db < -95) continue;
    if (db < floatData[i - 1] || db < floatData[i + 1]) continue;

    const freq = (i / floatData.length) * nyquist;
    peaks.push({ index: i, db, freq });
  }

  peaks.sort((left, right) => right.db - left.db);
  return peaks.slice(0, limit);
}

function renderPeaks(trackModel, peaks) {
  if (!peaks || peaks.length === 0) {
    trackModel.peaksContainer.innerHTML = '<div class="head">Top 10 picchi: nessun segnale</div>';
    return;
  }

  const lines = peaks
    .map((peak, idx) => {
      const note = freqToNoteName(peak.freq);
      return `${idx + 1}. ${peak.freq.toFixed(1)} Hz | ${note} | ${peak.db.toFixed(1)} dB`;
    })
    .join('<br />');

  trackModel.peaksContainer.innerHTML = `<div class="head">Top 10 picchi (freq + altezza)</div>${lines}`;
}

function animationLoop(nowMs) {
  const positionSec = getCurrentPositionSec();

  if (state.isPlaying && positionSec >= state.totalDurationSec && state.totalDurationSec > 0) {
    stopToStart();
  }

  updateTransportUi(positionSec);

  const shouldRefreshPeaks = nowMs >= state.peakUpdateAtMs;
  if (shouldRefreshPeaks) state.peakUpdateAtMs = nowMs + 220;

  for (const trackModel of state.trackModels.values()) {
    trackModel.analyser.getByteFrequencyData(trackModel.data);
    drawSpectrogramColumn(trackModel);

    if (shouldRefreshPeaks) {
      trackModel.analyser.getFloatFrequencyData(trackModel.floatData);
      const peaks = computeTopPeaks(trackModel, 10);
      renderPeaks(trackModel, peaks);
    }
  }

  state.rafId = requestAnimationFrame(animationLoop);
}

function ensureAudioContext() {
  if (state.audioContext) return;
  state.audioContext = new AudioContext();
  state.audioUnlocked = false;
  if (!state.rafId) {
    state.rafId = requestAnimationFrame(animationLoop);
  }
}

function normalizeText(value) {
  return String(value || '').trim();
}

async function requestJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ error: `${response.status}` }));
    throw new Error(payload.error || `Request failed (${response.status}).`);
  }
  return response.json();
}

async function loadSongs() {
  const payload = await requestJson('/api/songs');
  state.songs = Array.isArray(payload.songs) ? payload.songs : [];

  el.songSelect.innerHTML = '';
  for (const song of state.songs) {
    const option = document.createElement('option');
    option.value = song.id;
    option.textContent = song.title;
    el.songSelect.appendChild(option);
  }

  if (state.songs.length === 0) {
    setStatus('Nessun set completo trovato. Genera i MIDI in audio/midi/{legacy,neuralnote,cli}.', true);
    return;
  }

  setStatus(`Trovati ${state.songs.length} brani.`);
}

async function loadCurrentSong() {
  const selectedId = el.songSelect.value;
  if (!selectedId) return;

  ensureAudioContext();
  stopToStart();
  clearAllTrackModels();

  setStatus('Caricamento tracce...');

  const songPayload = await requestJson(`/api/song?id=${encodeURIComponent(selectedId)}`);
  state.currentSong = songPayload;

  const audioResponse = await fetch(songPayload.mp3AudioUrl);
  if (!audioResponse.ok) {
    throw new Error(`Impossibile caricare l'audio MP3 (${audioResponse.status}).`);
  }
  const audioBytes = await audioResponse.arrayBuffer();
  const mp3Buffer = await state.audioContext.decodeAudioData(audioBytes.slice(0));

  const mp3Track = createMp3TrackModel(mp3Buffer);
  const legacyTrack = createMidiTrackModel('legacy', songPayload.midiTracks.legacy);
  const neuralnoteTrack = createMidiTrackModel('neuralnote', songPayload.midiTracks.neuralnote);
  const cliTrack = createMidiTrackModel('cli', songPayload.midiTracks.cli);

  state.trackModels.set('mp3', mp3Track);
  state.trackModels.set('legacy', legacyTrack);
  state.trackModels.set('neuralnote', neuralnoteTrack);
  state.trackModels.set('cli', cliTrack);

  state.totalDurationSec = Math.max(
    mp3Track.durationSeconds,
    legacyTrack.durationSeconds,
    neuralnoteTrack.durationSeconds,
    cliTrack.durationSeconds,
    0
  );

  renderTrackMeta(mp3Track, { bpmPending: true });
  renderTrackMeta(legacyTrack);
  renderTrackMeta(neuralnoteTrack);
  renderTrackMeta(cliTrack);

  updateTransportUi(0);
  setSelectedTrack('mp3');

  setStatus(`Caricato: ${songPayload.title}. Calcolo BPM MP3 via Tempo-CNN C++...`);

  try {
    const tempoPayload = await requestJson(`/api/tempo-bpm?id=${encodeURIComponent(selectedId)}`);
    const bpm = Number(tempoPayload.bpm);
    mp3Track.bpm = Number.isFinite(bpm) ? bpm : null;
    mp3Track.tempoSource = normalizeText(tempoPayload.sourceLabel);
    mp3Track.tempoMapPoints = Number.isFinite(Number(tempoPayload.tempoMapPoints))
      ? Number(tempoPayload.tempoMapPoints)
      : null;
    renderTrackMeta(mp3Track, {
      tempoSource: mp3Track.tempoSource,
      tempoMapPoints: mp3Track.tempoMapPoints
    });
    setStatus(`Caricato: ${songPayload.title}.`);
  } catch (error) {
    renderTrackMeta(mp3Track, { bpmPending: false });
    setStatus(`Caricato con warning BPM: ${error.message}`, true);
  }
}

function bindUiEvents() {
  el.loadSong.addEventListener('click', async () => {
    try {
      await loadCurrentSong();
    } catch (error) {
      setStatus(error.message || String(error), true);
    }
  });

  el.playToggle.addEventListener('click', async () => {
    try {
      if (!state.currentSong) {
        setStatus('Carica prima un brano.', true);
        return;
      }
      await togglePlayPause();
    } catch (error) {
      reportUiError(error);
    }
  });

  el.testTone.addEventListener('click', async () => {
    try {
      await playTestTone();
    } catch (error) {
      reportUiError(error);
    }
  });

  el.testMp3.addEventListener('click', async () => {
    try {
      await playMp3Probe();
    } catch (error) {
      reportUiError(error);
    }
  });

  el.stopBtn.addEventListener('click', () => {
    stopToStart();
    updateTransportUi(0);
  });

  el.positionSlider.addEventListener('pointerdown', () => {
    state.isSeeking = true;
  });

  el.positionSlider.addEventListener('pointerup', () => {
    state.isSeeking = false;
    const ratio = clamp(Number(el.positionSlider.value) || 0, 0, 1);
    const target = ratio * state.totalDurationSec;

    if (state.isPlaying) {
      startPlaybackFromOffset(target);
    } else {
      state.transportOffsetSec = target;
      updateTransportUi(target);
    }
  });

  el.positionSlider.addEventListener('input', () => {
    if (!state.isSeeking) return;
    const ratio = clamp(Number(el.positionSlider.value) || 0, 0, 1);
    const target = ratio * state.totalDurationSec;
    updateTransportUi(target);
  });

  el.trackSelector.addEventListener('click', (event) => {
    const target = event.target;
    if (!(target instanceof HTMLButtonElement)) return;
    const trackKey = target.dataset.track;
    if (!TRACK_KEYS.includes(trackKey)) return;
    if (!state.trackModels.has(trackKey)) return;
    setSelectedTrack(trackKey);
    if (state.isPlaying) {
      const resumeAt = getCurrentPositionSec();
      startPlaybackFromOffset(resumeAt);
    }
  });

  if (el.playbackQuality) {
    el.playbackQuality.value = state.playbackQuality;
    el.playbackQuality.addEventListener('change', () => {
      const next = el.playbackQuality.value === PLAYBACK_QUALITY.BEST ? PLAYBACK_QUALITY.BEST : PLAYBACK_QUALITY.DEFAULT;
      state.playbackQuality = next;
      const label = next === PLAYBACK_QUALITY.BEST ? 'Best (senza voice cap)' : `default (voice cap ${DEFAULT_MIDI_VOICE_CAP})`;
      setStatus(`Qualita playback: ${label}.`);
    });
  }
}

async function bootstrap() {
  window.addEventListener('error', (event) => {
    reportUiError(event.error || event.message || 'Errore UI');
  });
  window.addEventListener('unhandledrejection', (event) => {
    reportUiError(event.reason || 'Promise rejection non gestita');
  });

  bindUiEvents();
  try {
    await loadSongs();
    if (state.songs.length > 0) {
      await loadCurrentSong();
    }
  } catch (error) {
    reportUiError(error);
  }
}

bootstrap();
