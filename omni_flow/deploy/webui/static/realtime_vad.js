// Browser-only segmentation VAD plus the lightweight barge-in fast gate.
// Server-authoritative Qwen turn segmentation lives in
// compute_flow/entry/realtime/vad.py; the fast gate never commits an utterance.

export class RealtimeBargeInGate {
  constructor(config = {}, onTrigger = null) {
    this.enabled = config.enabled !== false;
    this.energyThreshold = Math.max(0.001, Number(config.energy_threshold || 0.025));
    this.minSpeechMs = Math.max(0, Number(config.min_speech_ms || 96));
    // The playback reference is digital PCM RMS, while microphone echo is an
    // attenuated copy of it. Raise the interruption threshold while the
    // assistant is audibly playing so ordinary speaker leakage cannot confirm
    // a server-VAD barge-in candidate.
    this.echoEnergyRatio = Math.max(0, Number(config.echo_energy_ratio || 0.3));
    this.onTrigger = onTrigger;
    this.generationId = "";
    this.voiceMs = 0;
    this.triggered = false;
  }

  reset() {
    this.generationId = "";
    this.voiceMs = 0;
    this.triggered = false;
  }

  confirm(generationId) {
    const current = String(generationId || "");
    if (
      !this.enabled
        || !current
        || current !== this.generationId
        || this.triggered
        || this.voiceMs < this.minSpeechMs
    ) return false;
    this.triggered = true;
    this.onTrigger?.(current);
    return true;
  }

  update(energy, elapsedMs, generationId, playbackEnergy = 0, canTrigger = true) {
    const current = String(generationId || "");
    if (!this.enabled || !current) {
      this.reset();
      return false;
    }
    if (current !== this.generationId) {
      this.generationId = current;
      this.voiceMs = 0;
      this.triggered = false;
    }
    if (this.triggered) return false;
    const threshold = Math.max(
      this.energyThreshold,
      Math.max(0, Number(playbackEnergy) || 0) * this.echoEnergyRatio,
    );
    if (Number(energy) >= threshold) {
      this.voiceMs += Math.max(0, Number(elapsedMs) || 0);
    } else {
      this.voiceMs = 0;
    }
    return canTrigger ? this.confirm(current) : false;
  }
}

function encodePcm16Wav(chunks, sampleRate) {
  const sampleCount = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const buffer = new ArrayBuffer(44 + sampleCount * 2);
  const view = new DataView(buffer);
  const writeText = (offset, value) => {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  };
  writeText(0, "RIFF");
  view.setUint32(4, 36 + sampleCount * 2, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, sampleCount * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (const value of chunk) {
      const sample = Math.max(-1, Math.min(1, value));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export class PcmWavRecorder {
  constructor(source, context, onstop) {
    this.context = context;
    this.onstop = onstop;
    this.chunks = [];
    this.recording = false;
    this.processor = context.createScriptProcessor(4096, 1, 1);
    this.processor.onaudioprocess = (event) => {
      if (this.recording) this.chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
    };
    source.connect(this.processor);
    this.processor.connect(context.destination);
  }

  start() {
    this.chunks = [];
    this.recording = true;
  }

  async stop() {
    if (!this.recording) return;
    this.recording = false;
    const blob = encodePcm16Wav(this.chunks, this.context.sampleRate);
    this.chunks = [];
    await this.onstop(blob);
  }

  disconnect() {
    this.processor.disconnect();
    this.processor.onaudioprocess = null;
  }
}

export class BrowserRmsVad {
  constructor(stream, onSegment, config, onLevel = null, onSpeechStart = null, onError = null) {
    this.stream = stream;
    this.onSegment = onSegment;
    this.config = config;
    this.onLevel = onLevel;
    this.onSpeechStart = onSpeechStart;
    this.onError = onError;
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    this.context = new AudioContextClass({ sampleRate: config.sampleRateHz });
    this.source = this.context.createMediaStreamSource(stream);
    this.analyser = this.context.createAnalyser();
    this.analyser.fftSize = 1024;
    this.source.connect(this.analyser);
    this.buffer = new Float32Array(this.analyser.fftSize);
    this.recording = false;
    this.silenceMs = 0;
    this.voiceMs = 0;
    this.startedAt = 0;
    this.lastTickAt = performance.now();
    this.stopped = false;
    this.wavRecorder = new PcmWavRecorder(this.source, this.context, (blob) => {
      this.recording = false;
      this.silenceMs = 0;
      this.voiceMs = 0;
      this.onLevel?.(0, false);
      if (blob.size > 844) {
        Promise.resolve(this.onSegment(blob)).catch((error) => this.onError?.(error));
      }
    });
    this.tick = this.tick.bind(this);
  }

  start() { this.frame = requestAnimationFrame(this.tick); }

  async stop() {
    if (this.stopped) return;
    this.stopped = true;
    if (this.frame) cancelAnimationFrame(this.frame);
    if (this.wavRecorder.recording) {
      try { await this.wavRecorder.stop(); } catch { /* ignore */ }
    }
    this.wavRecorder.disconnect();
    this.stream.getTracks().forEach((track) => track.stop());
    try { await this.context.close(); } catch { /* ignore */ }
    this.onLevel?.(0, false);
  }

  tick() {
    if (this.stopped) return;
    const now = performance.now();
    const elapsedMs = Math.min(250, Math.max(1, now - this.lastTickAt));
    this.lastTickAt = now;
    this.analyser.getFloatTimeDomainData(this.buffer);
    let sum = 0;
    for (const sample of this.buffer) sum += sample * sample;
    const energy = Math.sqrt(sum / this.buffer.length);
    this.onLevel?.(energy, this.recording);
    if (energy > this.config.energyThreshold) {
      this.silenceMs = 0;
      this.voiceMs += elapsedMs;
      if (!this.recording && this.voiceMs >= this.config.minSpeechMs) {
        this.recording = true;
        this.startedAt = now;
        this.onSpeechStart?.();
        try { this.wavRecorder.start(); } catch { /* ignore */ }
      }
    } else {
      this.voiceMs = 0;
      if (this.recording) this.silenceMs += elapsedMs;
    }
    if (this.recording && this.wavRecorder.recording) {
      const segmentMs = now - this.startedAt;
      const stoppedBySilence = this.silenceMs >= this.config.silenceMs
        && segmentMs >= this.config.minSegmentMs;
      if (stoppedBySilence || segmentMs >= this.config.maxSegmentMs) {
        void this.wavRecorder.stop();
      }
    }
    this.frame = requestAnimationFrame(this.tick);
  }
}

const browserVadProviders = new Map();

export function registerBrowserVadProvider(name, factory, { overwrite = false } = {}) {
  const key = String(name || "").trim().toLowerCase();
  if (!key) throw new Error("Browser VAD provider name cannot be empty");
  if (typeof factory !== "function") throw new Error(`Browser VAD provider ${key} must be a function`);
  if (browserVadProviders.has(key) && !overwrite) {
    throw new Error(`Browser VAD provider ${key} is already registered`);
  }
  browserVadProviders.set(key, factory);
}

export function createBrowserVad(provider, ...args) {
  const key = String(provider || "browser_rms_vad").trim().toLowerCase();
  const factory = browserVadProviders.get(key);
  if (!factory) throw new Error(`Unsupported browser VAD provider ${provider}`);
  return factory(...args);
}

const rmsVadFactory = (...args) => new BrowserRmsVad(...args);
registerBrowserVadProvider("browser_rms_vad", rmsVadFactory);
registerBrowserVadProvider("rms", rmsVadFactory);
