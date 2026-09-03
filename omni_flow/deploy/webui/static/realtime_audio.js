// Lightweight capture-side cleanup for realtime PCM. Browser acoustic echo
// cancellation remains the first line of defence; this stage removes residual
// rumble, stationary noise and playback leakage before server VAD sees it.

function finiteNumber(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export class RealtimeAudioDenoiser {
  constructor(config = {}, sampleRate = 16000) {
    // Opt in per model so models with their own frontend DSP keep their
    // established capture contract.
    this.enabled = config.enabled === true;
    this.sampleRate = Math.max(8000, finiteNumber(sampleRate, 16000));
    this.highPassHz = Math.max(0, finiteNumber(config.high_pass_hz, 100));
    this.minNoiseFloor = Math.max(0, finiteNumber(config.min_noise_floor, 0.008));
    this.maxNoiseFloor = Math.max(
      this.minNoiseFloor,
      finiteNumber(config.max_noise_floor, 0.025),
    );
    this.noiseFloorRatio = Math.max(1, finiteNumber(config.noise_floor_ratio, 1.8));
    this.playbackEchoRatio = Math.max(0, finiteNumber(config.playback_echo_ratio, 0.65));
    this.playbackEchoMaxThreshold = Math.max(
      0,
      finiteNumber(config.playback_echo_max_threshold, 1),
    );
    this.playbackMinEnergy = Math.max(
      0,
      finiteNumber(config.playback_min_energy, 0.01),
    );
    this.playbackReleaseMs = Math.max(
      0,
      finiteNumber(config.playback_release_ms, 400),
    );
    this.attenuation = Math.min(
      1,
      Math.max(0, finiteNumber(config.attenuation, 0.03)),
    );
    this.inputGain = Math.min(
      3,
      Math.max(0.5, finiteNumber(config.input_gain, 1)),
    );
    this.noiseFloor = this.minNoiseFloor;
    this.gain = 1;
    this.previousInput = 0;
    this.previousOutput = 0;
    this.playbackReferenceEnergy = 0;
  }

  reset() {
    this.noiseFloor = this.minNoiseFloor;
    this.gain = 1;
    this.previousInput = 0;
    this.previousOutput = 0;
    this.playbackReferenceEnergy = 0;
  }

  process(input, playbackEnergy = 0) {
    if (!(input instanceof Float32Array) || !input.length) {
      return { samples: input, energy: 0, gain: this.gain, gated: false };
    }
    if (!this.enabled) {
      let energySquared = 0;
      for (const sample of input) energySquared += sample * sample;
      return {
        samples: input,
        energy: Math.sqrt(energySquared / input.length),
        gain: 1,
        gated: false,
      };
    }

    const output = new Float32Array(input.length);
    const cutoff = Math.min(this.highPassHz, this.sampleRate * 0.45);
    const rc = cutoff > 0 ? 1 / (2 * Math.PI * cutoff) : 0;
    const dt = 1 / this.sampleRate;
    const highPassAlpha = cutoff > 0 ? rc / (rc + dt) : 0;
    let energySquared = 0;
    for (let index = 0; index < input.length; index += 1) {
      const sample = input[index];
      const filtered = cutoff > 0
        ? highPassAlpha * (this.previousOutput + sample - this.previousInput)
        : sample;
      this.previousInput = sample;
      this.previousOutput = filtered;
      const amplified = Math.max(-1, Math.min(1, filtered * this.inputGain));
      output[index] = amplified;
      energySquared += amplified * amplified;
    }

    const frameEnergy = Math.sqrt(energySquared / input.length);
    const currentReferenceEnergy = Math.max(0, finiteNumber(playbackEnergy, 0));
    const blockMs = input.length / this.sampleRate * 1000;
    const release = this.playbackReleaseMs > 0
      ? Math.exp(-blockMs / this.playbackReleaseMs)
      : 0;
    this.playbackReferenceEnergy = Math.max(
      currentReferenceEnergy,
      this.playbackReferenceEnergy * release,
    );
    const referenceEnergy = this.playbackReferenceEnergy;
    // Learn only quiet, playback-free frames. A slow upward rate prevents an
    // utterance that begins immediately after opening the microphone from
    // being mistaken for the room's stationary noise floor.
    if (referenceEnergy < this.playbackMinEnergy && frameEnergy <= this.maxNoiseFloor) {
      const rate = frameEnergy <= this.noiseFloor ? 0.12 : 0.015;
      this.noiseFloor = Math.min(
        this.maxNoiseFloor,
        Math.max(
          this.minNoiseFloor,
          this.noiseFloor * (1 - rate) + frameEnergy * rate,
        ),
      );
    }

    const stationaryNoiseThreshold = Math.max(
      this.minNoiseFloor,
      this.noiseFloor * this.noiseFloorRatio,
    );
    const echoThreshold = referenceEnergy >= this.playbackMinEnergy
      ? Math.min(
        this.playbackEchoMaxThreshold,
        referenceEnergy * this.playbackEchoRatio,
      )
      : 0;
    const threshold = Math.max(stationaryNoiseThreshold, echoThreshold);
    const gated = this.enabled && frameEnergy < threshold;
    const targetGain = gated ? this.attenuation : 1;
    const previousGain = this.gain;
    this.gain = targetGain;
    // A whole ScriptProcessor block is roughly 128 ms at 16 kHz, which is
    // already long enough to trip the old VAD. Complete the gain transition
    // in 5 ms and hold it for the rest of the block.
    const transitionSamples = Math.min(
      output.length,
      Math.max(1, Math.round(this.sampleRate * 0.005)),
    );
    let processedEnergySquared = 0;
    for (let index = 0; index < output.length; index += 1) {
      const progress = Math.min(1, (index + 1) / transitionSamples);
      const gain = previousGain + (this.gain - previousGain) * progress;
      output[index] *= gain;
      processedEnergySquared += output[index] * output[index];
    }
    return {
      samples: output,
      energy: Math.sqrt(processedEnergySquared / output.length),
      gain: this.gain,
      gated,
    };
  }
}
