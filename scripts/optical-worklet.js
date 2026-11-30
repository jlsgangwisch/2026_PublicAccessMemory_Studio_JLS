
class OpticalSoundtrackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    // C Minor Pentatonic 
    this.scaleHz = [
      130.81, // C3
      155.56, // Eb3
      174.61, // F3
      196.00, // G3
      233.08, // Bb3
      261.63, // C4
      311.13, // Eb4
      349.23, // F4
      392.00, // G4
      466.16, // Bb4
      523.25, // C5
      622.25  // Eb5
    ];

    this.numBands = this.scaleHz.length;
    this.phases = new Float32Array(this.numBands);
    this.currentGains = new Float32Array(this.numBands);
    this.targetGains = new Float32Array(this.numBands);

    // pad chord
    for (let b = 0; b < this.numBands; b += 2) {
      this.targetGains[b] = 0.04;
    }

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
          sum += lumaCol[i] * 0.4 + contrast * 1.5;
          count++;
        }

        const avgEnergy = count > 0 ? sum / count : 0;
        const registerTaper = 1.0 - (b / this.numBands) * 0.35;
        this.targetGains[b] = Math.min(0.28, Math.pow(avgEnergy, 1.25) * 0.34 * registerTaper);
      }
    };
  }

  process(inputs, outputs) {
    const output = outputs[0]?.[0];
    if (!output) return true;

    const twoPi = Math.PI * 2;
    const invSampleRate = 1.0 / sampleRate;
    const smoothCoeff = 0.0008;

    for (let i = 0; i < output.length; i++) {
      let sample = 0.0;

      for (let b = 0; b < this.numBands; b++) {
        this.currentGains[b] += (this.targetGains[b] - this.currentGains[b]) * smoothCoeff;

        const gain = this.currentGains[b];
        if (gain > 0.00001) {
          const phase = this.phases[b];
          const wave = Math.sin(phase) * 0.85 + Math.sin(phase * 2.0) * 0.15;
          sample += wave * gain;
        }

        this.phases[b] += twoPi * this.scaleHz[b] * invSampleRate;
        if (this.phases[b] >= twoPi) {
          this.phases[b] -= twoPi;
        }
      }

      output[i] = Math.tanh(sample * 1.4);
    }

    return true;
  }
}

registerProcessor("optical-soundtrack-processor", OpticalSoundtrackProcessor);
