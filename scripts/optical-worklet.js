class OpticalSoundtrackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    // Lush C Minor 9 / Dorian harmonic voicing (Just-Intonation inspired ratios from C2 = 65.41 Hz)
    // Eliminates dissonant beating while providing deep sub-bass and crystalline upper shimmer
    this.scaleHz = [
      65.41,  // C2  (1:1 sub fundamental)
      98.11,  // G2  (3:2 fifth)
      130.81, // C3  (2:1 octave)
      156.97, // Eb3 (6:5 minor third)
      196.22, // G3  (3:2 fifth)
      235.46, // Bb3 (9:5 minor seventh)
      261.63, // C4  (4:1 octave)
      294.33, // D4  (9:2 warm ninth)
      313.95, // Eb4 (12:5 minor third)
      392.44, // G4  (6:1 fifth)
      470.93, // Bb4 (18:5 minor seventh)
      588.67, // D5  (9:1 crystalline ninth)
      784.88  // G5  (12:1 high shimmer)
    ];

    this.numBands = this.scaleHz.length;
    this.phasesA = new Float32Array(this.numBands);
    this.phasesB = new Float32Array(this.numBands);
    this.lfoPhases = new Float32Array(this.numBands);
    this.lfoRates = new Float32Array(this.numBands);
    this.detuneHz = new Float32Array(this.numBands);

    this.currentGains = new Float32Array(this.numBands);
    this.targetGains = new Float32Array(this.numBands);

    // Initialize organic analog chorus detuning and slow breathing LFOs per band
    for (let b = 0; b < this.numBands; b++) {
      // Stagger initial phases so oscillators don't spike together
      this.phasesA[b] = (b * 1.618) % (Math.PI * 2);
      this.phasesB[b] = (b * 2.718) % (Math.PI * 2);
      this.lfoPhases[b] = (b * 0.91) % (Math.PI * 2);

      // Very slow breathing rates (0.04 Hz to 0.14 Hz -> 7 to 25 second cycles)
      this.lfoRates[b] = 0.04 + (b / this.numBands) * 0.10;

      // Gentle chorus detune: tighter in the bass, wider shimmer in the highs
      const sign = b % 2 === 0 ? 1 : -1;
      this.detuneHz[b] = sign * (0.18 + (b / this.numBands) * 0.85);
    }

    // Warm starting ambient pad chord (C2, G2, C3, G3, D4)
    this.targetGains[0] = 0.09;
    this.targetGains[1] = 0.06;
    this.targetGains[2] = 0.05;
    this.targetGains[4] = 0.04;
    this.targetGains[7] = 0.03;

    this.port.onmessage = (event) => {
      const column = event.data;
      if (!column || column.length === 0) return;

      const len = column.length;
      const bandSize = Math.max(1, Math.floor(len / this.numBands));

      let meanLuma = 0;
      const lumaCol = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        const l = Math.max(0, Math.min(1, (column[i] + 1.0) * 0.5));
        lumaCol[i] = l;
        meanLuma += l;
      }
      meanLuma /= len;

      for (let b = 0; b < this.numBands; b++) {
        const flippedBand = this.numBands - 1 - b;
        const start = flippedBand * bandSize;
        const end = flippedBand === this.numBands - 1 ? len : start + bandSize;

        let sum = 0;
        let count = 0;
        for (let i = start; i < end; i++) {
          const contrast = Math.abs(lumaCol[i] - meanLuma);
          // Emphasize visual contours & glowing neural clusters
          sum += lumaCol[i] * 0.30 + contrast * 1.85;
          count++;
        }

        const avgEnergy = count > 0 ? sum / count : 0;

        // Soft noise-gate threshold so quiet backgrounds stay serene instead of muddy
        const gatedEnergy = Math.max(0, avgEnergy - 0.08);

        // Give sub-bass (b=0,1) warm presence and gently taper the highest overtones
        const registerTaper = b < 2 ? 1.15 : 1.0 - (b / this.numBands) * 0.42;
        const baseBed = b === 0 || b === 1 || b === 4 ? 0.035 : 0.0;

        this.targetGains[b] = Math.min(
          0.26,
          baseBed + Math.pow(gatedEnergy, 1.45) * 0.36 * registerTaper
        );
      }
    };
  }

  process(inputs, outputs) {
    const outGroup = outputs[0];
    const left = outGroup?.[0];
    const right = outGroup?.[1];
    if (!left) return true;

    const twoPi = Math.PI * 2;
    const invSampleRate = 1.0 / sampleRate;

    for (let i = 0; i < left.length; i++) {
      let sumL = 0.0;
      let sumR = 0.0;

      for (let b = 0; b < this.numBands; b++) {
        // Asymmetric envelope: smooth bloom on attack, long dreamy tail on release
        const target = this.targetGains[b];
        const current = this.currentGains[b];
        const envCoeff = target > current ? 0.00035 : 0.00009;
        this.currentGains[b] += (target - current) * envCoeff;

        const gain = this.currentGains[b];
        if (gain > 0.00001) {
          // Slow breathing modulation per harmonic band
          const lfo = 0.72 + 0.28 * Math.sin(this.lfoPhases[b]);
          const effectiveGain = gain * lfo;

          const pA = this.phasesA[b];
          const pB = this.phasesB[b];

          // Timbre shifts smoothly by register: pure warm sine in bass, glassy bell overtones in highs
          const highMix = (b / this.numBands) * 0.22;
          const voiceA = Math.sin(pA) * (1.0 - highMix) + Math.sin(pA * 2.0) * highMix;
          const voiceB = Math.sin(pB) * (1.0 - highMix) + Math.sin(pB * 3.0) * (highMix * 0.45);

          // Gentle stereo panning: bass centered, upper harmonics drift left/right
          const pan = (b < 2 ? 0.0 : Math.sin(this.lfoPhases[b] * 0.7) * 0.65);
          const gainL = effectiveGain * (0.5 - pan * 0.35);
          const gainR = effectiveGain * (0.5 + pan * 0.35);

          sumL += (voiceA * 0.6 + voiceB * 0.4) * gainL;
          sumR += (voiceB * 0.6 + voiceA * 0.4) * gainR;
        }

        const baseFreq = this.scaleHz[b];
        // Subtle pitch drift (+/- 0.15%) for tape-like hypnagogic warmth
        const pitchDrift = 1.0 + Math.sin(this.lfoPhases[b]) * 0.0015;

        this.phasesA[b] += twoPi * (baseFreq * pitchDrift) * invSampleRate;
        if (this.phasesA[b] >= twoPi) this.phasesA[b] -= twoPi;

        this.phasesB[b] += twoPi * (baseFreq * pitchDrift + this.detuneHz[b]) * invSampleRate;
        if (this.phasesB[b] >= twoPi) this.phasesB[b] -= twoPi;

        this.lfoPhases[b] += twoPi * this.lfoRates[b] * invSampleRate;
        if (this.lfoPhases[b] >= twoPi) this.lfoPhases[b] -= twoPi;
      }

      // Soft tube-style saturation keeps chords warm and never harsh
      left[i] = Math.tanh(sumL * 1.65);
      if (right) {
        right[i] = Math.tanh(sumR * 1.65);
      }
    }

    return true;
  }
}

registerProcessor("optical-soundtrack-processor", OpticalSoundtrackProcessor);
