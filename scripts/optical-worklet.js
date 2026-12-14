class OpticalSoundtrackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    // Column 0: Bass Drone frequencies (C2, G2, C3)
    this.droneHz = [65.41, 98.11, 130.81];

    // Column 1: Mid Harmony Scale (C Minor 9 / Dorian: C3 -> G4)
    this.midScaleHz = [
      130.81, // C3
      146.83, // D3
      155.56, // Eb3
      174.61, // F3
      196.00, // G3
      220.00, // A3
      233.08, // Bb3
      261.63, // C4
      293.66, // D4
      311.13, // Eb4
      349.23, // F4
      392.00  // G4
    ];

    // Column 2: High Harmony Scale (G4 -> D6)
    this.highScaleHz = [
      392.00, // G4
      440.00, // A4
      466.16, // Bb4
      523.25, // C5
      587.33, // D5
      622.25, // Eb5
      698.46, // F5
      783.99, // G5
      880.00, // A5
      932.33, // Bb5
      1046.50, // C6
      1174.66  // D6
    ];

    // Voice allocation:
    // Voices 0..2 = Column 0 (Drone)
    // Voice  3    = Column 1 (Mid Harmony Note)
    // Voice  4    = Column 2 (High Harmony Note)
    this.numVoices = 5;
    this.phasesA = new Float32Array(this.numVoices);
    this.phasesB = new Float32Array(this.numVoices);
    this.lfoPhases = new Float32Array(this.numVoices);
    this.lfoRates = new Float32Array([0.07, 0.11, 0.15, 0.22, 0.29]);
    this.detuneHz = new Float32Array([0.22, -0.31, 0.45, 0.65, -0.85]);

    this.currentFreqs = new Float32Array([65.41, 98.11, 130.81, 261.63, 523.25]);
    this.targetFreqs = new Float32Array(this.currentFreqs);

    this.currentGains = new Float32Array(this.numVoices);
    this.targetGains = new Float32Array(this.numVoices);

    // Track previous luminosity & scale degree for Columns 1 and 2 to detect changes
    this.prevColLuma = new Float32Array([0.5, 0.5, 0.5]);
    this.prevNoteIdx = new Int32Array([-1, -1, -1]);
    this.holdFrames = new Int32Array(3);

    for (let v = 0; v < this.numVoices; v++) {
      this.phasesA[v] = (v * 1.618) % (Math.PI * 2);
      this.phasesB[v] = (v * 2.718) % (Math.PI * 2);
      this.lfoPhases[v] = (v * 0.91) % (Math.PI * 2);
    }

    this.port.onmessage = (event) => {
      const data = event.data;
      if (!data || data.length < 3) return;

      const totalLen = data.length;
      const colLen = Math.floor(totalLen / 3);

      // --- COLUMN 0: CONTINUOUS BASS DRONE ---
      {
        let sumLuma = 0;
        let sumContrast = 0;
        for (let i = 0; i < colLen; i++) {
          const l = Math.max(0, Math.min(1, (data[i] + 1.0) * 0.5));
          sumLuma += l;
        }
        const meanLuma = sumLuma / colLen;
        for (let i = 0; i < colLen; i++) {
          const l = Math.max(0, Math.min(1, (data[i] + 1.0) * 0.5));
          sumContrast += Math.abs(l - meanLuma);
        }
        const avgContrast = sumContrast / colLen;

        // Drone stays steadily present with gentle brightness/contrast breathing
        const droneBase = 0.08 + meanLuma * 0.08 + avgContrast * 0.14;
        this.targetGains[0] = Math.min(0.22, droneBase);
        this.targetGains[1] = Math.min(0.16, droneBase * 0.72);
        this.targetGains[2] = Math.min(0.12, (0.03 + avgContrast * 0.25));
      }

      // --- COLUMNS 1 & 2: QUANTIZED HARMONIC NOTES ON LUMINOSITY CHANGE ---
      const harmonyCols = [
        { col: 1, voice: 3, scale: this.midScaleHz, maxGain: 0.28 },
        { col: 2, voice: 4, scale: this.highScaleHz, maxGain: 0.22 }
      ];

      for (const cfg of harmonyCols) {
        const offset = cfg.col * colLen;
        let sumLuma = 0;

        // Weight the middle-to-upper region slightly more so sky/motion triggers clearly
        for (let i = 0; i < colLen; i++) {
          const l = Math.max(0, Math.min(1, (data[offset + i] + 1.0) * 0.5));
          sumLuma += l;
        }
        const avgLuma = sumLuma / colLen;
        const deltaLuma = Math.abs(avgLuma - this.prevColLuma[cfg.col]);
        this.prevColLuma[cfg.col] = avgLuma;

        // Map luminosity (0.0..1.0) to a quantized scale note index
        const scaled = Math.pow(avgLuma, 0.95) * (cfg.scale.length - 1);
        const noteIdx = Math.max(0, Math.min(cfg.scale.length - 1, Math.round(scaled)));

        const noteChanged = noteIdx !== this.prevNoteIdx[cfg.col];
        const significantShift = deltaLuma > 0.018;

        if (noteChanged || significantShift) {
          this.prevNoteIdx[cfg.col] = noteIdx;
          this.targetFreqs[cfg.voice] = cfg.scale[noteIdx];

          // Trigger a note envelope proportional to how strongly the brightness changed
          const velocity = Math.min(1.0, 0.45 + deltaLuma * 14.0);
          this.targetGains[cfg.voice] = cfg.maxGain * velocity;
          this.holdFrames[cfg.col] = 6; // Hold peak briefly before decaying
        } else if (this.holdFrames[cfg.col] > 0) {
          this.holdFrames[cfg.col]--;
        } else {
          // Decay back toward silence when luminosity is static
          this.targetGains[cfg.voice] = 0.0;
        }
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

    // Stereo panning for the 5 voices:
    // [Drone C2, Drone G2, Drone C3, Mid Harmony, High Harmony]
    const voicePan = [0.0, -0.18, 0.18, -0.42, 0.42];

    for (let i = 0; i < left.length; i++) {
      let sumL = 0.0;
      let sumR = 0.0;

      for (let v = 0; v < this.numVoices; v++) {
        // Fast pitch snap (0.04) so quantized notes lock in cleanly without rubbery pitch bends
        this.currentFreqs[v] += (this.targetFreqs[v] - this.currentFreqs[v]) * 0.04;

        // Plucked/bell envelope for harmony voices (3 & 4), slow swell for drone (0..2)
        const isHarmony = v >= 3;
        const attack = isHarmony ? 0.0065 : 0.0008;
        const release = isHarmony ? 0.00028 : 0.0004;

        const target = this.targetGains[v];
        const current = this.currentGains[v];
        const envCoeff = target > current ? attack : release;
        this.currentGains[v] += (target - current) * envCoeff;

        const gain = this.currentGains[v];
        if (gain > 0.00001) {
          const lfoDepth = isHarmony ? 0.15 : 0.35;
          const lfo = (1.0 - lfoDepth) + lfoDepth * (0.5 + 0.5 * Math.sin(this.lfoPhases[v]));
          const effectiveGain = gain * lfo;

          const pA = this.phasesA[v];
          const pB = this.phasesB[v];

          // Warm fundamental + gentle octave/fifth harmonic overtone for bell-like clarity
          const overtoneMix = isHarmony ? 0.22 : 0.12;
          const voiceA = Math.sin(pA) * (1.0 - overtoneMix) + Math.sin(pA * 2.0) * overtoneMix;
          const voiceB = Math.sin(pB) * (1.0 - overtoneMix) + Math.sin(pB * 3.0) * (overtoneMix * 0.35);

          const pan = voicePan[v] + Math.sin(this.lfoPhases[v] * 0.5) * 0.12;
          const gainL = effectiveGain * (0.5 - pan * 0.4);
          const gainR = effectiveGain * (0.5 + pan * 0.4);

          sumL += (voiceA * 0.6 + voiceB * 0.4) * gainL;
          sumR += (voiceB * 0.6 + voiceA * 0.4) * gainR;
        }

        const freq = this.currentFreqs[v];
        const drift = isHarmony ? 1.0 : 1.0 + Math.sin(this.lfoPhases[v]) * 0.0012;

        this.phasesA[v] += twoPi * (freq * drift) * invSampleRate;
        if (this.phasesA[v] >= twoPi) this.phasesA[v] -= twoPi;

        this.phasesB[v] += twoPi * (freq * drift + this.detuneHz[v]) * invSampleRate;
        if (this.phasesB[v] >= twoPi) this.phasesB[v] -= twoPi;

        this.lfoPhases[v] += twoPi * this.lfoRates[v] * invSampleRate;
        if (this.lfoPhases[v] >= twoPi) this.lfoPhases[v] -= twoPi;
      }

      left[i] = Math.tanh(sumL * 0.9);
      if (right) {
        right[i] = Math.tanh(sumR * 0.9);
      }
    }

    return true;
  }
}

registerProcessor("optical-soundtrack-processor", OpticalSoundtrackProcessor);
