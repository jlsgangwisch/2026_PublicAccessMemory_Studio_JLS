class OpticalSoundtrackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

        // Column 1: Dark, tight low-mid intervals (D2 -> A3)
    this.midScaleHz = [
      73.42,  // D2
      77.78,  // Eb2 (gritty minor 2nd rub)
      110.00, // A2 (fifth)
      146.83, // D3
      155.56, // Eb3
      164.81, // E3
      220.00  // A3
    ];

    // Column 2: Moody, lower-register harmonic shimmer (D3 -> E4)
    this.highScaleHz = [
      146.83, // D3
      164.81, // E3
      174.61, // F3
      220.00, // A3
      233.08, // Bb3 (darker Phrygian/Aeolian tension)
      293.66, // D4
      329.63  // E4
    ];


    // 7 dual-oscillator voices:
    // 0, 1, 2 = Column 0 Grungy Sub & Bass Drone (D1, D2, A2)
    // 3, 4, 5 = Column 1 Mid Harmony Triad Chord (Root, 3rd, 5th)
    // 6       = Column 2 High Harmony Lead Note
    this.numVoices = 7;
    this.phasesA = new Float32Array(this.numVoices);
    this.phasesB = new Float32Array(this.numVoices);
    this.lfoPhases = new Float32Array(this.numVoices);
    this.lfoRates = new Float32Array([0.08, 0.13, 0.17, 0.21, 0.24, 0.27, 0.31]);

    // Heavy detune on drone (0..2) for thick analog grunge; subtle chorus on harmony (3..6)
    //this.detuneHz = new Float32Array([0.45, -0.75, 1.10, 0.45, -0.55, 0.65, -0.85]);
    this.detuneHz = new Float32Array([0.65, -1.15, 1.60, 1.25, -1.45, 1.85, -2.10]);

    this.currentFreqs = new Float32Array([
      36.71, 73.42, 110.00,       // Deep D1 + D2 + A2 drone
      293.66, 349.23, 440.00,     // Initial Dm chord (D4, F4, A4)
      440.00                      // High lead (A4)
    ]);
    this.targetFreqs = new Float32Array(this.currentFreqs);

    // Start drone audible immediately
    this.currentGains = new Float32Array([0.25, 0.28, 0.20, 0.0, 0.0, 0.0, 0.0]);
    this.targetGains = new Float32Array([0.28, 0.30, 0.22, 0.0, 0.0, 0.0, 0.0]);

    this.prevPixels = null;
    this.cooldownFrames = new Int32Array(3);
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

      if (!this.prevPixels || this.prevPixels.length !== totalLen) {
        this.prevPixels = new Float32Array(totalLen);
        for (let i = 0; i < totalLen; i++) {
          this.prevPixels[i] = Math.max(0, Math.min(1, (data[i] + 1.0) * 0.5));
        }
        return;
      }

      // --- COLUMN 0: LOUD, GRUNGY SUB & BASS DRONE (D1, D2, A2) ---
      {
        let sumLuma = 0;
        let sumContrast = 0;
        for (let i = 0; i < colLen; i++) {
          const l = Math.max(0, Math.min(1, (data[i] + 1.0) * 0.5));
          sumLuma += l;
          this.prevPixels[i] = l;
        }
        const meanLuma = sumLuma / colLen;
        for (let i = 0; i < colLen; i++) {
          const l = Math.max(0, Math.min(1, (data[i] + 1.0) * 0.5));
          sumContrast += Math.abs(l - meanLuma);
        }
        const avgContrast = sumContrast / colLen;

        const baseDrive = 0.24 + meanLuma * 0.14 + avgContrast * 0.25;
        this.targetGains[0] = Math.min(0.38, baseDrive);        // D1 sub growl
        this.targetGains[1] = Math.min(0.36, baseDrive * 0.95); // D2 fundamental
        this.targetGains[2] = Math.min(0.26, 0.12 + avgContrast * 0.35); // A2 fifth
      }

      // --- COLUMN 1 (3-NOTE D DORIAN CHORD) & COLUMN 2 (SINGLE HIGH NOTE) ---
      const harmonyCols = [
        { col: 1, voices: new Array(3, 4, 5), scale: this.midScaleHz, maxGain: 0.16, minCooldown: 18, isChord: true },
        { col: 2, voices: new Array(6),       scale: this.highScaleHz, maxGain: 0.22, minCooldown: 12, isChord: false }
      ];

      for (const cfg of harmonyCols) {
        const offset = cfg.col * colLen;
        let maxDiff = 0;
        let activeY = 0;
        let activeLuma = 0;

        for (let y = 0; y < colLen; y++) {
          const idx = offset + y;
          const l = Math.max(0, Math.min(1, (data[idx] + 1.0) * 0.5));
          const diff = Math.abs(l - this.prevPixels[idx]);
          // Smooth reference slowly so neural shimmer doesn't constantly re-trigger
          this.prevPixels[idx] += (l - this.prevPixels[idx]) * 0.20;

          if (diff > maxDiff) {
            maxDiff = diff;
            activeY = y;
            activeLuma = l;
          }
        }

        // Decay volume after brief hold so notes never stick on
        if (this.holdFrames[cfg.col] > 0) {
          this.holdFrames[cfg.col]--;
        } else {
          for (const v of cfg.voices) {
            this.targetGains[v] = 0.0;
          }
        }

        if (this.cooldownFrames[cfg.col] > 0) {
          this.cooldownFrames[cfg.col]--;
          continue;
        }

        // Require substantial change (0.09) to ignore background neural flicker
        if (maxDiff > 0.035) {
          const heightNorm = 1.0 - activeY / Math.max(1, colLen - 1);
          const pitchControl = heightNorm * 0.55 + activeLuma * 0.45;

          const maxRootIdx = cfg.isChord ? cfg.scale.length - 5 : cfg.scale.length - 1;
          const rootIdx = Math.max(
            0,
            Math.min(maxRootIdx, Math.floor(pitchControl * (maxRootIdx + 1)))
          );

          const velocity = Math.min(1.0, 0.5 + (maxDiff - 0.08) * 3.0);

          if (cfg.isChord) {
            this.targetFreqs[3] = cfg.scale[rootIdx];
            this.targetFreqs[4] = cfg.scale[rootIdx + 2];
            this.targetFreqs[5] = cfg.scale[rootIdx + 4];

            this.targetGains[3] = cfg.maxGain * velocity;
            this.targetGains[4] = cfg.maxGain * 0.85 * velocity;
            this.targetGains[5] = cfg.maxGain * 0.78 * velocity;
          } else {
            this.targetFreqs[6] = cfg.scale[rootIdx];
            this.targetGains[6] = cfg.maxGain * velocity;
          }

          this.holdFrames[cfg.col] = 24;
          this.cooldownFrames[cfg.col] = cfg.minCooldown;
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

    const voicePan = [0.0, -0.25, 0.25, -0.55, -0.32, -0.10, 0.48];

    for (let i = 0; i < left.length; i++) {
      let sumL = 0.0;
      let sumR = 0.0;

      for (let v = 0; v < this.numVoices; v++) {
        const isHarmony = v >= 3;

        //this.currentFreqs[v] += (this.targetFreqs[v] - this.currentFreqs[v]) * 0.08;
        this.currentFreqs[v] += (this.targetFreqs[v] - this.currentFreqs[v]) * 0.004;


        const attack = isHarmony ? 0.008 : 0.0015;
        const release = isHarmony ? 0.00025 : 0.0004;

        const target = this.targetGains[v];
        const current = this.currentGains[v];
        this.currentGains[v] += (target - current) * (target > current ? attack : release);

        const gain = this.currentGains[v];
        if (gain > 0.00001) {
          const lfoDepth = isHarmony ? 0.18 : 0.40;
          const lfo = (1.0 - lfoDepth) + lfoDepth * (0.5 + 0.5 * Math.sin(this.lfoPhases[v]));
          const effectiveGain = gain * lfo;

          const pA = this.phasesA[v];
          const pB = this.phasesB[v];

          let voiceA, voiceB;

          if (!isHarmony) {
            // HEAVY GRUNGY BASS DRONE: Stacked saw/square harmonics + overdrive saturation
            const rawA =
              Math.sin(pA) * 0.65 +
              Math.sin(pA * 2.0) * 0.45 +
              Math.sin(pA * 3.0) * 0.35 +
              Math.sin(pA * 4.0) * 0.22 +
              Math.sin(pA * 5.0) * 0.14;
            const rawB =
              Math.sin(pB) * 0.60 +
              Math.sin(pB * 2.0) * 0.48 +
              Math.sin(pB * 3.0) * 0.35 +
              Math.sin(pB * 5.0) * 0.20;
            voiceA = Math.tanh(rawA * 2.1);
            voiceB = Math.tanh(rawB * 2.1);
          } else {
            // WARM, CLEAN HARMONY CHORDS & MELODY
            //const overtoneMix = 0.24;
            //voiceA = Math.sin(pA) * (1.0 - overtoneMix) + Math.sin(pA * 2.0) * overtoneMix;
            //voiceB = Math.sin(pB) * (1.0 - overtoneMix) + Math.sin(pB * 3.0) * (overtoneMix * 0.45);
            const rawA = Math.sin(pA) * 0.65 + Math.sin(pA * 2.0) * 0.35 + Math.sin(pA * 3.0) * 0.25;
        const rawB = Math.sin(pB) * 0.65 + Math.sin(pB * 1.5) * 0.30 + Math.sin(pB * 3.0) * 0.25;
        voiceA = Math.tanh(rawA * 1.8);
        voiceB = Math.tanh(rawB * 1.8);
          }

          const pan = voicePan[v] + Math.sin(this.lfoPhases[v] * 0.6) * 0.15;
          const gainL = effectiveGain * (0.5 - pan * 0.4);
          const gainR = effectiveGain * (0.5 + pan * 0.4);

          sumL += (voiceA * 0.55 + voiceB * 0.45) * gainL;
          sumR += (voiceB * 0.55 + voiceA * 0.45) * gainR;
        }

        const freq = this.currentFreqs[v];
        //const drift = isHarmony ? 1.0 : 1.0 + Math.sin(this.lfoPhases[v]) * 0.0045;
            const drift = 1.0 + Math.sin(this.lfoPhases[v]) * (isHarmony ? 0.006 : 0.005);

        this.phasesA[v] += twoPi * (freq * drift) * invSampleRate;
        if (this.phasesA[v] >= twoPi) this.phasesA[v] -= twoPi;

        this.phasesB[v] += twoPi * (freq * drift + this.detuneHz[v]) * invSampleRate;
        if (this.phasesB[v] >= twoPi) this.phasesB[v] -= twoPi;

        this.lfoPhases[v] += twoPi * this.lfoRates[v] * invSampleRate;
        if (this.lfoPhases[v] >= twoPi) this.lfoPhases[v] -= twoPi;
      }

      left[i] = Math.tanh(sumL * 1.65);
      if (right) {
        right[i] = Math.tanh(sumR * 1.65);
      }
    }

    return true;
  }
}

registerProcessor("optical-soundtrack-processor", OpticalSoundtrackProcessor);
