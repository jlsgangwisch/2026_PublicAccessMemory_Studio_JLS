
const opticalComputeWGSL = /* wgsl */ `
//compute shader
//samples vertical line of pixels down center
//converts each pixels brightness  into a normalized number between -1:1
//should be copied into const in main script file

//the three columns pulling from
struct SampleCols {                                                     //? Why struct?
  col0: f32,
  col1: f32,
  col2: f32,
  pad: f32, // Uniform buffers require 16-byte alignment                //?
};

//a group is like a folder
//binding is the index within the folder                                
@group(0) @binding(0) var inputTex: texture_2d<f32>;                    //32-bit floating point, pixel channels read between 0-1     
@group(0) @binding(1) var<storage, read_write> audioOut: array<f32>;    //32-bit audio array
@group(0) @binding(2) var<uniform> cols: SampleCols;                    //3 sample columns

@compute @workgroup_size(64)                                            //(64, 1, 1), 64 parallel threads
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(inputTex);                               //textureDimensions returns (width,height)
  let y = id.x;

  if (y >= dims.y) {
    return;
  }

  // Convert normalized 0.0..1.0 positions into pixel X coordinates
  let maxX = f32(dims.x - 1u);
  let x0 = u32(clamp(cols.col0 * maxX, 0.0, maxX));
  let x1 = u32(clamp(cols.col1 * maxX, 0.0, maxX));
  let x2 = u32(clamp(cols.col2 * maxX, 0.0, maxX));

  let c0 = textureLoad(inputTex, vec2<u32>(x0, y), 0).rgb;
  let c1 = textureLoad(inputTex, vec2<u32>(x1, y), 0).rgb;
  let c2 = textureLoad(inputTex, vec2<u32>(x2, y), 0).rgb;


  let lumaWeights = vec3<f32>(0.2126, 0.7152, 0.0722);
  let lum0 = dot(c0, lumaWeights);
  let lum1 = dot(c1, lumaWeights);
  let lum2 = dot(c2, lumaWeights);

  let h = dims.y;
  audioOut[y] = (lum0 * 2.0) - 1.0;
  audioOut[h + y] = (lum1 * 2.0) - 1.0;
  audioOut[h * 2u + y] = (lum2 * 2.0) - 1.0;
}
`;

class WebGPUOpticalSoundtrack {
  constructor(device, options = {}) {
    this.device = device;
    this.gainValue = options.gain ?? 0.65;
    this.workletUrl = options.workletUrl ?? "./scripts/optical-worklet.js";

    this.audioCtx = null;
    this.workletNode = null;
    this.lowPassFilter = null;
    this.isRunning = false;
    this.isStarting = false;
    this.isMapping = false;

    this.pipeline = null;
    this.storageBuffer = null;
    this.readbackBuffer = null;
    this.currentHeight = 0;
    this.colData = new Float32Array([0.25, 0.5, 0.75, 0.0]);
    this.colUniformBuffer = this.device.createBuffer({
      size: this.colData.byteLength, // 16 bytes
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.randomizeColumns();

  }

  async start() {
    if (!this.audioCtx) {
      this.audioCtx = window.sharedAudioCtx || new (window.AudioContext || window.webkitAudioContext)();
    }

    if (this.audioCtx.state !== "running") {
      try {
        await this.audioCtx.resume();
      } catch (e) {
        console.warn("AudioContext resume pending user gesture:", e);
      }
    }

    if (this.isRunning || this.isStarting) return;
    this.isStarting = true;

    try {
      this._initComputePipeline();
      await this.audioCtx.audioWorklet.addModule(this.workletUrl);

      this.workletNode = new AudioWorkletNode(
        this.audioCtx,
        "optical-soundtrack-processor"
      );

      // Subsonic High-Pass Filter
      const highPass = this.audioCtx.createBiquadFilter();
      highPass.type = "highpass";
      highPass.frequency.value = 30;

      // Dynamic Warm Low-Pass Filter
      this.lowPassFilter = this.audioCtx.createBiquadFilter();
      this.lowPassFilter.type = "lowpass";
      this.lowPassFilter.frequency.value = 1100;
      this.lowPassFilter.Q.value = 3.8;

      // Ambient Stereo Echo / Delay Loop
      const delay = this.audioCtx.createDelay(2.0);
      delay.delayTime.value = 0.375;

      const feedback = this.audioCtx.createGain();
      feedback.gain.value = 0.42;

      const wetGain = this.audioCtx.createGain();
      wetGain.gain.value = 0.62;

      // Master Output Gain
      const masterGain = this.audioCtx.createGain();
      masterGain.gain.value = this.gainValue;

      this.workletNode.connect(highPass);
      highPass.connect(this.lowPassFilter);

      // Dry path
      this.lowPassFilter.connect(masterGain);

      // Wet echo path
      this.lowPassFilter.connect(delay);
      delay.connect(feedback);
      feedback.connect(delay);
      delay.connect(wetGain);
      wetGain.connect(masterGain);

      masterGain.connect(this.audioCtx.destination);
      this.isRunning = true;
      console.log("Musical Optical Soundtrack active! AudioContext state:", this.audioCtx.state);
    } catch (err) {
      console.error("Failed to start AudioContext / AudioWorklet:", err);
    } finally {
      this.isStarting = false;
    }
  }

  _initComputePipeline() {
    const shaderModule = this.device.createShaderModule({
      code: opticalComputeWGSL,
    });

    this.pipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: {
        module: shaderModule,
        entryPoint: "main",
      },
    });
  }

  _ensureBuffers(height) {
    if (this.currentHeight === height && this.storageBuffer) return;

    if (this.storageBuffer) this.storageBuffer.destroy();
    if (this.readbackBuffer) this.readbackBuffer.destroy();

    this.currentHeight = height;
    const byteSize = height * 3 * Float32Array.BYTES_PER_ELEMENT;

    this.storageBuffer = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.readbackBuffer = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  randomizeColumns() {
    // Pick 3 random positions away from the extreme outer edges (0.05 to 0.95)
    this.colData[0] = 0.05 + Math.random() * 0.9;
    this.colData[1] = 0.05 + Math.random() * 0.9;
    this.colData[2] = 0.05 + Math.random() * 0.9;
    this.device.queue.writeBuffer(this.colUniformBuffer, 0, this.colData);
  }


  encodeSample(commandEncoder, texture) {
    if (!this.isRunning || this.isMapping) return;

    const height = texture.height;
    this._ensureBuffers(height);

    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.createView() },
        { binding: 1, resource: { buffer: this.storageBuffer } },
        { binding: 2, resource: { buffer: this.colUniformBuffer } },
      ],
    });

    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(height / 64));
    pass.end();

    commandEncoder.copyBufferToBuffer(
  this.storageBuffer,
  0,
  this.readbackBuffer,
  0,
  height * 3 * Float32Array.BYTES_PER_ELEMENT // <-- Multiply height by 3 here too
);
  }

  async readSamples() {
    if (!this.isRunning || this.isMapping || !this.readbackBuffer) return;

    this.isMapping = true;
    try {
      await this.readbackBuffer.mapAsync(GPUMapMode.READ);
      const mappedRange = this.readbackBuffer.getMappedRange();
      const audioBuffer = new Float32Array(mappedRange.slice(0));
      this.readbackBuffer.unmap();

      if (this.lowPassFilter && this.audioCtx && audioBuffer.length > 0) {
        let sumAbs = 0;
        const step = Math.max(1, Math.floor(audioBuffer.length / 64));
        let count = 0;
        for (let i = 0; i < audioBuffer.length; i += step) {
          sumAbs += (audioBuffer[i] + 1.0) * 0.5;
          count++;
        }
        const avgBrightness = count > 0 ? sumAbs / count : 0.3;
        const targetCutoff = 380 + Math.pow(avgBrightness, 1.2) * 2200;
        this.lowPassFilter.frequency.setTargetAtTime(
          targetCutoff,
          this.audioCtx.currentTime,
          0.12
        );
      }

      if (this.workletNode) {
        this.workletNode.port.postMessage(audioBuffer, [audioBuffer.buffer]);
      }
    } finally {
      this.isMapping = false;
    }
  }
}

// ============================================================================
// 2. Shared-Weight Spatio-Temporal ConvNet (Zero Texture-Format Hazards)
// ============================================================================

/**
 * Uses a Fragment Render Pass (not a storage texture) to write `predOutTex`,
 * ensuring 100% compatibility across Firefox, Chrome, and Safari WebGPU.
 * Total network size: 267 shared float weights (~1.06 KB).
 */
const convInferFragmentWGSL = /* wgsl */`
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var prev1Tex: texture_2d<f32>;
@group(0) @binding(2) var lastPredTex: texture_2d<f32>;
@group(0) @binding(3) var prev2Tex: texture_2d<f32>;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  var pos = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0)
  );
  var out: VertexOutput;
  let p = pos[vertexIndex];
  out.position = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
  return out;
}

fn loadClamped(tex: texture_2d<f32>, coord: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
  let c = clamp(coord, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(tex, vec2<u32>(c), 0).rgb;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(prev1Tex));
  let pos = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));

  let centerSample = textureLoad(prev1Tex, vec2<u32>(pos), 0);
  if (centerSample.a < 0.5) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  let currCenter = centerSample.rgb;
  let prevLiveCenter = textureLoad(prev2Tex, vec2<u32>(pos), 0).rgb;
  let prevFeedback = textureLoad(lastPredTex, vec2<u32>(pos), 0).rgb;

  let lumaW = vec3<f32>(0.299, 0.587, 0.114);
  var x: array<f32, 18>;
  var idx = 0u;
  var edgeEnergy = 0.0;
  var motionEnergy = length(currCenter - prevLiveCenter) * 3.0;

  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let samplePos = pos + vec2<i32>(dx, dy);
      let cLive = loadClamped(prev1Tex, samplePos, dims);
      let cPrevLive = loadClamped(prev2Tex, samplePos, dims);
      let cFb = loadClamped(lastPredTex, samplePos, dims);

      let localContrast = cLive - currCenter;
      let temporalDiff = cLive - cPrevLive;
      let fbContrast = cFb - prevFeedback;

      edgeEnergy += length(localContrast) + length(fbContrast) * 0.4;
      motionEnergy += length(temporalDiff);

      // Use color-neutral luminance for spatial/temporal features so no RGB channel dominates
      let diffVal = dot(localContrast, lumaW) + dot(temporalDiff, lumaW) * 1.4;
      let fbVal = dot(fbContrast, lumaW);

      x[idx] = diffVal * 4.5;
      x[idx + 9u] = fbVal * 4.5;
      idx = idx + 1u;
    }
  }

  let clusterMask = smoothstep(0.04, 0.38, edgeEnergy);
  let motionMask = smoothstep(0.05, 0.30, motionEnergy);

  var h: array<f32, 24>;
  for (var j = 0u; j < 24u; j = j + 1u) {
    var sum = weights[432u + j];
    for (var i = 0u; i < 18u; i = i + 1u) {
      sum += x[i] * weights[i * 24u + j];
    }
    h[j] = tanh(sum);
  }

  let gain = mix(0.0, 0.55, motionMask);
  var outDelta: array<f32, 3>;
  for (var k = 0u; k < 3u; k = k + 1u) {
    var sum = weights[528u + k];
    for (var j = 0u; j < 24u; j = j + 1u) {
      sum += h[j] * weights[456u + j * 3u + k];
    }
    outDelta[k] = clamp(sum * gain, -0.28, 0.28);
  }


    let rawDelta = vec3<f32>(outDelta[0], outDelta[1], outDelta[2]);

  // 1. Extract a single neutral brightness/texture modulation from the network
  let lumaDelta = dot(rawDelta, vec3<f32>(0.299, 0.587, 0.114));

  // 2. Keep only a tiny fraction (18%) of the raw color shift so edges stay natural
  let subtleChroma = (rawDelta - vec3<f32>(lumaDelta)) * 0.18;

  let activeMask = motionMask * mix(0.6, 1.0, clusterMask);
  let modulatedDelta = (vec3<f32>(lumaDelta) + subtleChroma) * activeMask;


  let liveSnap = mix(1.0, 0.25, motionMask);
  let anchorBase = mix(prevFeedback, currCenter, liveSnap);

  let targetColor = clamp(
    anchorBase + modulatedDelta,
    vec3<f32>(0.0),
    vec3<f32>(1.0)
  );

  // Fade stationary trails faster (0.14 instead of 0.06) so shadow ghosts don't linger
  let blendRate = mix(0.14, 0.38, motionMask);
  let smoothFeedback = mix(prevFeedback, targetColor, blendRate);

  return vec4<f32>(smoothFeedback, 1.0);
}

`;



const convTrainComputeWGSL = /* wgsl */`
struct TrainParams {
  learningRate: f32,
  pad1: f32,
  pad2: f32,
  pad3: f32,
};

@group(0) @binding(0) var<storage, read_write> weights: array<f32>;
@group(0) @binding(1) var prev1Tex: texture_2d<f32>;
@group(0) @binding(2) var prev2Tex: texture_2d<f32>;
@group(0) @binding(3) var lastPredTex: texture_2d<f32>;
@group(0) @binding(4) var<uniform> params: TrainParams;
@group(0) @binding(5) var<storage, read_write> velocity: array<f32>;

// Only 1,072 bytes total (well within WebGPU's 16,384-byte limit)
// Change 267 -> 531:
var<workgroup> sharedGrads: array<atomic<i32>, 531>;
var<workgroup> sharedCount: atomic<i32>;


fn loadClamped(tex: texture_2d<f32>, coord: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
  let c = clamp(coord, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(tex, vec2<u32>(c), 0).rgb;
}

@compute @workgroup_size(16, 9)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  // Initialize shared atomics across 144 threads (4 slots per thread)
  for (var s = 0u; s < 4u; s = s + 1u) {
    let gIdx = tid * 4u + s;
    if (gIdx < 531u) {
      atomicStore(&sharedGrads[gIdx], 0);
    }
  }
  if (tid == 0u) {
    atomicStore(&sharedCount, 0);
  }
  workgroupBarrier();

  let dims = vec2<i32>(textureDimensions(prev1Tex));
  let gx = i32(lid.x);
  let gy = i32(lid.y);
  let sx = ((gx * 2 + 1) * dims.x) / 32;
  let sy = ((gy * 2 + 1) * dims.y) / 18;
  let pos = vec2<i32>(sx, sy);

  let centerSample = textureLoad(prev1Tex, vec2<u32>(pos), 0);
  if (centerSample.a >= 0.5) {
    let currCenter = centerSample.rgb;
    let prevLiveCenter = loadClamped(prev2Tex, pos, dims);
    let lastPred = loadClamped(lastPredTex, pos, dims);

    var x: array<f32, 18>;
    var idx = 0u;
    var edgeEnergy = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        let samplePos = pos + vec2<i32>(dx, dy);
        let cLive = loadClamped(prev2Tex, samplePos, dims);
        let cFb = loadClamped(lastPredTex, samplePos, dims);

        let localContrast = cLive - prevLiveCenter;
        let fbContrast = cFb - lastPred;
        edgeEnergy += length(localContrast) + length(fbContrast) * 0.5;

        let chan = idx % 3u;
        var diffVal = localContrast.r;
        var fbVal = fbContrast.r;
        if (chan == 1u) {
          diffVal = localContrast.g;
          fbVal = fbContrast.g;
        }
        if (chan == 2u) {
          diffVal = localContrast.b;
          fbVal = fbContrast.b;
        }

        x[idx] = diffVal * 5.5;
        x[idx + 9u] = fbVal * 7.5;
        idx = idx + 1u;
      }
    }

    let clusterWeight = smoothstep(0.12, 0.65, edgeEnergy);
    if (clusterWeight >= 0.05) {
           var h: array<f32, 24>;
      for (var j = 0u; j < 24u; j = j + 1u) {
        var sum = weights[432u + j];
        for (var i = 0u; i < 18u; i = i + 1u) {
          sum += x[i] * weights[i * 24u + j];
        }
        h[j] = tanh(sum * 1.65);
      }

      let err = (lastPred - currCenter) * clusterWeight;
      let dOut = array<f32, 3>(err.r, err.g, err.b);
      let scale = 65536.0;

      var dHidden: array<f32, 24>;
      for (var j = 0u; j < 24u; j = j + 1u) {
        var dh = 0.0;
        for (var k = 0u; k < 3u; k = k + 1u) {
          let wIdx = 456u + j * 3u + k;
          atomicAdd(&sharedGrads[wIdx], i32(h[j] * dOut[k] * scale));
          dh += weights[wIdx] * dOut[k];
        }
        dHidden[j] = dh * (1.0 - h[j] * h[j]);
      }

      for (var k = 0u; k < 3u; k = k + 1u) {
        atomicAdd(&sharedGrads[528u + k], i32(dOut[k] * scale));
      }

      for (var j = 0u; j < 24u; j = j + 1u) {
        atomicAdd(&sharedGrads[432u + j], i32(dHidden[j] * scale));
        for (var i = 0u; i < 18u; i = i + 1u) {
          atomicAdd(&sharedGrads[i * 24u + j], i32(x[i] * dHidden[j] * scale));
        }
      }

      atomicAdd(&sharedCount, i32(clusterWeight * scale));
    }
  }


  workgroupBarrier();

  if (tid == 0u) {
    let scale = 65536.0;
    let totalSamples = f32(atomicLoad(&sharedCount)) / scale;

    let lr = params.learningRate;
    if (totalSamples > 0.0) {
      let invSamples = 1.0 / totalSamples;
      for (var idx = 0u; idx < 531u; idx = idx + 1u) {
        let sumGrad = f32(atomicLoad(&sharedGrads[idx])) / scale;
        let grad = clamp(sumGrad * invSamples, -0.35, 0.35);
        velocity[idx] = velocity[idx] * 0.65 + grad * 0.35;

        if (idx >= 528u) {
          weights[idx] = clamp(weights[idx] * 0.90 - lr * 0.25 * velocity[idx], -0.15, 0.15);
        } else {
          weights[idx] = weights[idx] * 0.9985 - lr * velocity[idx];
        }
      }

    }
  }
}
`;


const blitRenderWGSL = /* wgsl */`
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  var pos = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0)
  );
  var out: VertexOutput;
  let p = pos[vertexIndex];
  out.position = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
  return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  return textureSample(srcTex, srcSampler, in.uv);
}
`;

class WebGPUNeuralPredictor {
  constructor(device, options = {}) {
    this.device = device;
    this.gridWidth = options.width ?? 640;
    this.gridHeight = options.height ?? 360;
    this.learningRate = options.learningRate ?? 0.22; // Smoothly amplified via momentum
    this.showNeural = options.showNeural ?? true;
    this.frameCount = 0;

    this._initResources();
  }

  _initResources() {
    const w = this.gridWidth;
    const h = this.gridHeight;

    const blitModule = this.device.createShaderModule({ code: blitRenderWGSL });
    this.dsPipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: { module: blitModule, entryPoint: "vs_main" },
      fragment: {
        module: blitModule,
        entryPoint: "fs_main",
        targets: [{ format: "rgba8unorm" }],
      },
      primitive: { topology: "triangle-strip" },
    });

    this.dsSampler = this.device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
    });

    const inferModule = this.device.createShaderModule({ code: convInferFragmentWGSL });
    this.inferPipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: { module: inferModule, entryPoint: "vs_main" },
      fragment: {
        module: inferModule,
        entryPoint: "fs_main",
        targets: [{ format: "rgba8unorm" }],
      },
      primitive: { topology: "triangle-strip" },
    });

    const trainModule = this.device.createShaderModule({ code: convTrainComputeWGSL });
    this.trainPipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: { module: trainModule, entryPoint: "main" },
    });

    const makeGridTex = () =>
      this.device.createTexture({
        size: [w, h],
        format: "rgba8unorm",
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
      });

    this.framePrev3Tex = makeGridTex();
    this.framePrev2Tex = makeGridTex();
    this.framePrev1Tex = makeGridTex();
    this.lastPredTex = makeGridTex();
    this.predOutTex = makeGridTex();

        const totalFloats = 531;
    const initWeights = new Float32Array(totalFloats);
    for (let i = 0; i < totalFloats; i++) {
      const s = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
      const rand = s - Math.floor(s);
      initWeights[i] = (rand - 0.5) * 0.45;
    }


    this.weightsBuffer = this.device.createBuffer({
      size: initWeights.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.weightsBuffer, 0, initWeights);

    this.velocityBuffer = this.device.createBuffer({
      size: initWeights.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.velocityBuffer, 0, new Float32Array(totalFloats));

    this.paramsBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

        this.inferBindGroup = this.device.createBindGroup({
      layout: this.inferPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.weightsBuffer } },
        { binding: 1, resource: this.framePrev1Tex.createView() },
        { binding: 2, resource: this.lastPredTex.createView() },
        { binding: 3, resource: this.framePrev2Tex.createView() },
      ],
    });



    this.trainBindGroup = this.device.createBindGroup({
      layout: this.trainPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.weightsBuffer } },
        { binding: 1, resource: this.framePrev1Tex.createView() },
        { binding: 2, resource: this.framePrev2Tex.createView() },
        { binding: 3, resource: this.lastPredTex.createView() },
        { binding: 4, resource: { buffer: this.paramsBuffer } },
        { binding: 5, resource: { buffer: this.velocityBuffer } },
      ],
    });
  }

    reset() {
    const totalFloats = 531;
    const initWeights = new Float32Array(totalFloats);
    for (let i = 0; i < totalFloats; i++) {
      const s = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
      const rand = s - Math.floor(s);
      initWeights[i] = (rand - 0.5) * 0.45;
    }

    // 1. Restore initial pseudo-random weights and zero out momentum velocity
    this.device.queue.writeBuffer(this.weightsBuffer, 0, initWeights);
    this.device.queue.writeBuffer(this.velocityBuffer, 0, new Float32Array(totalFloats));

    // 2. Reset frame counter and reseed temporal history textures on the next frame
    this.frameCount = 0;
    this.needsReseed = true;
    this.showNeural = true;
  }



    step(commandEncoder, sceneTex, allowTrain = true) {
    const w = this.gridWidth;
    const h = this.gridHeight;

    // Only advance framePrev2Tex when a new video frame was uploaded (!allowTrain)
    // so motionEnergy compares the current video frame against the last actual video frame
    if (!allowTrain) {
      commandEncoder.copyTextureToTexture(
        { texture: this.framePrev2Tex },
        { texture: this.framePrev3Tex },
        [w, h]
      );
      commandEncoder.copyTextureToTexture(
        { texture: this.framePrev1Tex },
        { texture: this.framePrev2Tex },
        [w, h]
      );
    }

    commandEncoder.copyTextureToTexture(
      { texture: this.predOutTex },
      { texture: this.lastPredTex },
      [w, h]
    );


    const dsBindGroup = this.device.createBindGroup({
      layout: this.dsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: sceneTex.createView() },
        { binding: 1, resource: this.dsSampler },
      ],
    });

    const dsPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.framePrev1Tex.createView(),
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    dsPass.setPipeline(this.dsPipeline);
    dsPass.setBindGroup(0, dsBindGroup);
    dsPass.draw(4);
    dsPass.end();

    if (this.needsReseed) {
      commandEncoder.copyTextureToTexture(
        { texture: this.framePrev1Tex },
        { texture: this.framePrev2Tex },
        [w, h]
      );
      commandEncoder.copyTextureToTexture(
        { texture: this.framePrev1Tex },
        { texture: this.framePrev3Tex },
        [w, h]
      );
      commandEncoder.copyTextureToTexture(
        { texture: this.framePrev1Tex },
        { texture: this.lastPredTex },
        [w, h]
      );
      this.needsReseed = false;
    }




    const paramData = new Float32Array([this.learningRate, 0, 0, 0]);
    this.device.queue.writeBuffer(this.paramsBuffer, 0, paramData);

    if (allowTrain && this.frameCount >= 3 && this.frameCount % 2 === 0) {
      const trainPass = commandEncoder.beginComputePass();
      trainPass.setPipeline(this.trainPipeline);
      trainPass.setBindGroup(0, this.trainBindGroup);
      trainPass.dispatchWorkgroups(1);
      trainPass.end();
    }

    const inferPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.predOutTex.createView(),
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    inferPass.setPipeline(this.inferPipeline);
    inferPass.setBindGroup(0, this.inferBindGroup);
    inferPass.draw(4);
    inferPass.end();

    this.frameCount++;
  }
}



// ============================================================================
// 3. Main Application Initialization & Render Loop (Dual Stream + Blue Key)
// ============================================================================

async function init() {
  const canvas = document.getElementById("glcanvas");

  if (!navigator.gpu) {
    console.error("WebGPU is not supported in this browser.");
    return;
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    console.error("No WebGPU adapter found.");
    return;
  }
  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu");
  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();

  context.configure({
    device,
    format: presentationFormat,
    alphaMode: "opaque",
  });

  const soundtrack = new WebGPUOpticalSoundtrack(device, {
  gain: 0.32,
  workletUrl: `./scripts/optical-worklet.js?v=${Date.now()}`,
});

  const neuralPredictor = new WebGPUNeuralPredictor(device, {
    width: 640,
    height: 360,
    learningRate: 0.16,
    showNeural: true, // 'N' = pure un-tinted neural output, 'O' = original composited streams
  });

  // Dual-Stream Compositor with Blue-Screen Chroma Key on the Top Layer
    // Dual-Stream Compositor with Blue-Screen Chroma Key + Recursive Camera Feedback
    const shaderModule = device.createShaderModule({
    code: `
      struct Uniforms {
        canvasAspect: f32,
        baseStreamAspect: f32,
        topStreamAspect: f32,
        keyThreshold: f32,
        bgColor: vec3<f32>,
        keySoftness: f32,
        fbZoom: f32,
        fbAngle: f32,
        fbAmount: f32,
        pad0: f32,
      };

      @group(0) @binding(0) var<uniform> u: Uniforms;
      @group(0) @binding(1) var mediaSampler: sampler;
      @group(0) @binding(2) var baseStreamTex: texture_2d<f32>;
      @group(0) @binding(3) var topStreamTex: texture_2d<f32>;
      @group(0) @binding(4) var feedbackTex: texture_2d<f32>;

      struct VertexOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) uv: vec2<f32>,
      };

      @vertex
      fn vs_main(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
        var pos = array<vec2<f32>, 4>(
          vec2<f32>(-1.0, -1.0),
          vec2<f32>( 1.0, -1.0),
          vec2<f32>(-1.0,  1.0),
          vec2<f32>( 1.0,  1.0)
        );
        var out: VertexOutput;
        let p = pos[vertexIndex];
        out.position = vec4<f32>(p, 0.0, 1.0);
        out.uv = vec2<f32>(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
        return out;
      }

      fn containUV(uv: vec2<f32>, canvasAspect: f32, mediaAspect: f32) -> vec2<f32> {
        var scale = vec2<f32>(1.0, 1.0);
        if (canvasAspect > mediaAspect) {
          scale.x = mediaAspect / canvasAspect;
        } else {
          scale.y = canvasAspect / mediaAspect;
        }
        return (uv - 0.5) / scale + 0.5;
      }

      fn blueKeyAlpha(rgb: vec3<f32>, threshold: f32, softness: f32) -> f32 {
        let maxOther = max(rgb.r, rgb.g * 0.85);
        let blueness = rgb.b - maxOther;
        return 1.0 - smoothstep(threshold, threshold + softness, blueness);
      }

      fn feedbackUV(uv: vec2<f32>, zoom: f32, angle: f32) -> vec2<f32> {
        let centered = uv - 0.5;
        let c = cos(angle);
        let s = sin(angle);
        let rotated = vec2<f32>(
          centered.x * c - centered.y * s,
          centered.x * s + centered.y * c
        );
        return rotated * zoom + 0.5+ vec2<f32>(0.0, 0.001);
      }

      @fragment
      fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
        let bg = vec4<f32>(u.bgColor, 0.0);

        // 1. Bottom Layer (Base Stream)
        var baseUV = containUV(in.uv, u.canvasAspect, u.baseStreamAspect);
        baseUV.y += 0.025;
        let baseSample = textureSample(baseStreamTex, mediaSampler, baseUV);
        var baseColor = bg.rgb;
        var inBounds = 0.0;
        if (baseUV.x >= 0.0 && baseUV.x <= 1.0 && baseUV.y >= 0.05 && baseUV.y <= 1.0) {
          baseColor = baseSample.rgb;
          inBounds = 1.0;
        }

        // 2. Top Layer (Overlay Stream with Blue Chroma Key)
        var topUV = containUV(in.uv, u.canvasAspect, u.topStreamAspect);
        topUV.y += 0.025;
        let topSample = textureSample(topStreamTex, mediaSampler, topUV);
        var topAlpha = 0.0;
        if (topUV.x >= 0.0 && topUV.x <= 1.0 && topUV.y >= 0.05 && topUV.y <= 1.0) {
          topAlpha = blueKeyAlpha(topSample.rgb, u.keyThreshold, u.keySoftness);
          inBounds = 1.0;
        }

        let liveComposited = mix(baseColor, topSample.rgb, topAlpha);

        // 3. Controlled Recursive Camera Feedback
        let fbUV = feedbackUV(in.uv, u.fbZoom, u.fbAngle);
        let fbColor = textureSample(feedbackTex, mediaSampler, fbUV).rgb;
        let composited = mix(liveComposited, fbColor, u.fbAmount);

        return vec4<f32>(composited, inBounds);
      }
    `,
  });



  const pipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: shaderModule, entryPoint: "vs_main" },
    fragment: {
      module: shaderModule,
      entryPoint: "fs_main",
      targets: [{ format: presentationFormat }],
    },
    primitive: { topology: "triangle-strip" },
  });

  const displayShaderModule = device.createShaderModule({
    code: `
      struct DisplayUniforms {
        showNeural: f32,
        pad0: f32,
        pad1: f32,
        pad2: f32,
      };

      @group(0) @binding(0) var<uniform> display: DisplayUniforms;
      @group(0) @binding(1) var linearSampler: sampler;
      @group(0) @binding(2) var baseSceneTex: texture_2d<f32>;
      @group(0) @binding(3) var neuralPredTex: texture_2d<f32>;

      struct VertexOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) uv: vec2<f32>,
      };

      @vertex
      fn vs_main(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
        var pos = array<vec2<f32>, 4>(
          vec2<f32>(-1.0, -1.0),
          vec2<f32>( 1.0, -1.0),
          vec2<f32>(-1.0,  1.0),
          vec2<f32>( 1.0,  1.0)
        );
        var out: VertexOutput;
        let p = pos[vertexIndex];
        out.position = vec4<f32>(p, 0.0, 1.0);
        out.uv = vec2<f32>(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
        return out;
      }
fn sampleSmooth(tex: texture_2d<f32>, samp: sampler, uv: vec2<f32>) -> vec4<f32> {
  let texSize = vec2<f32>(textureDimensions(tex));
  let pixel = uv * texSize + 0.5;
  let f = fract(pixel);
  let smoothed = f * f * (3.0 - 2.0 * f);
  let finalUV = (floor(pixel) + smoothed - 0.5) / texSize;
  return textureSample(tex, samp, finalUV);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  let baseSample = textureSample(baseSceneTex, linearSampler, in.uv);
  if (baseSample.a < 0.5) {
    return vec4<f32>(19.0 / 255.0, 18.0 / 255.0, 20.0 / 255.0, 1.0);
  }
  let predColor = sampleSmooth(neuralPredTex, linearSampler, in.uv).rgb;

  let selector = step(0.5, display.showNeural);
  let outColor = mix(baseSample.rgb, predColor, selector);
  return vec4<f32>(outColor, 1.0);
}

    `,
  });

  const displayPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: displayShaderModule, entryPoint: "vs_main" },
    fragment: {
      module: displayShaderModule,
      entryPoint: "fs_main",
      targets: [{ format: presentationFormat }],
    },
    primitive: { topology: "triangle-strip" },
  });

  const displayUniformData = new Float32Array([
    neuralPredictor.showNeural ? 1.0 : 0.0,
    0,
    0,
    0,
  ]);
  const displayUniformBuffer = device.createBuffer({
    size: displayUniformData.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  // Uniform layout (32 bytes / 8 floats):
  // [0] canvasAspect, [1] baseStreamAspect, [2] topStreamAspect, [3] keyThreshold
  // [4..6] bgColor (vec3<f32>), [7] keySoftness
    const feedbackState = {
    enabled: true,
    zoom: 1.00001,
    angle: 0.000,
    amount: 0.65,
  };

  // Uniform layout (48 bytes / 12 floats):
  // [0] canvasAspect, [1] baseStreamAspect, [2] topStreamAspect, [3] keyThreshold
  // [4..6] bgColor (vec3<f32>), [7] keySoftness
  // [8] fbZoom, [9] fbAngle, [10] fbAmount, [11] pad0
  const uniformData = new Float32Array(12);
  uniformData[3] = 0.04; // Blue key threshold
  uniformData[4] = 19 / 255;
  uniformData[5] = 18 / 255;
  uniformData[6] = 20 / 255;
  uniformData[7] = 0.12; // Blue key edge softness
  uniformData[8] = feedbackState.zoom;
  uniformData[9] = feedbackState.angle;
  uniformData[10] = feedbackState.amount;

  const uniformBuffer = device.createBuffer({
    size: uniformData.byteLength, // 48 bytes
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });


  const sampler = device.createSampler({
    magFilter: "linear",
    minFilter: "linear",
    addressModeU: "clamp-to-edge",
    addressModeV: "clamp-to-edge",
  });

  function createMediaTexture(width, height) {
    const tex = device.createTexture({
      size: [width, height],
      format: "rgba8unorm",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    device.queue.writeTexture(
      { texture: tex },
      new Uint8Array(width * height * 4),
      { bytesPerRow: width * 4 },
      [width, height]
    );
    return tex;
  }

  const STREAM_WIDTH = 1280;
  const STREAM_HEIGHT = 720;

  let baseStreamTex = createMediaTexture(STREAM_WIDTH, STREAM_HEIGHT);
  let topStreamTex = createMediaTexture(STREAM_WIDTH, STREAM_HEIGHT);
  let bindGroup = null;

      function rebuildBindGroup() {
    bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: sampler },
        { binding: 2, resource: baseStreamTex.createView() },
        { binding: 3, resource: topStreamTex.createView() },
        { binding: 4, resource: neuralPredictor.lastPredTex.createView() },
      ],
    });
  }


  rebuildBindGroup();

  let sceneTex = null;
  let finalTex = null;
  let displayBindGroup = null;

  function createSceneTextures(width, height) {
    if (sceneTex) sceneTex.destroy();
    if (finalTex) finalTex.destroy();

    sceneTex = device.createTexture({
      size: [width, height],
      format: presentationFormat,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });

    finalTex = device.createTexture({
      size: [width, height],
      format: presentationFormat,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });

    displayBindGroup = device.createBindGroup({
      layout: displayPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: displayUniformBuffer } },
        { binding: 1, resource: sampler },
        { binding: 2, resource: sceneTex.createView() },
        { binding: 3, resource: neuralPredictor.predOutTex.createView() },
      ],
    });
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
    createSceneTextures(canvas.width, canvas.height);
  }
  window.addEventListener("resize", resize);
  resize();
  // ==========================================================================
  // 4. Dual Stream Slot Management & Polling (with Truncated-Frame Protection)
  // ==========================================================================

  const WORKER_BASE_URL = "https://stream0.jgang1.workers.dev";
  const TOTAL_STREAMS = 13;

  const STREAM_POLL_INTERVALS = {
    0: 15000,
    1: 15000,
    2: 15000,
    3: 1000,
    4: 15000,
    5: 15000,
    6: 15000,
    7: 15000,
    8: 15000,
    9: 15000,
    10: 15000,
    11: 15000,
    12: 15000,
  };

  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = STREAM_WIDTH;
  cropCanvas.height = STREAM_HEIGHT;
  const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });
  const checkCanvas = document.createElement("canvas");
  checkCanvas.width = 64;
  checkCanvas.height = 64;
  const checkCtx = checkCanvas.getContext("2d", { willReadFrequently: true });
  function createStreamSlot() {
    return {
      validImg: null,
      dirty: false,
      camIndex: -1,
      gen: 0,
      retries: 0,
      pollTimer: null,
      abortController: null,
    };
  }

  const baseSlot = createStreamSlot();
  const topSlot = createStreamSlot();

  function stopSlotPolling(slot) {
    if (slot.pollTimer) {
      clearTimeout(slot.pollTimer);
      slot.pollTimer = null;
    }
    if (slot.abortController) {
      slot.abortController.abort();
      slot.abortController = null;
    }
  }
  // Reconnect to the same camera with a short, capped backoff. No cameras are ever skipped.
  function recoverSlot(slot, camIndex, gen) {
    if (slot.gen !== gen) return;
    slot.retries++;
    const delay = Math.min(300 * slot.retries, 2000);
    slot.pollTimer = setTimeout(() => fetchStreamFrame(slot, camIndex, gen), delay);
  }

  async function fetchStreamFrame(slot, camIndex, gen) {
    const isCurrent = () => slot.gen === gen;
    if (!isCurrent()) return;

    const controller = new AbortController();
    slot.abortController = controller;

    let stalled = false;
    let stallTimer = null;
    const resetWatchdog = () => {
      clearTimeout(stallTimer);
      stallTimer = setTimeout(() => {
        stalled = true;
        controller.abort();
      }, 5000);
    };
    resetWatchdog();

    let needsRecovery = false;
    try {
      const url = `${WORKER_BASE_URL}/?cam=${camIndex}&t=${Date.now()}`;
      const res = await fetch(url, { cache: "no-store", signal: controller.signal });
      if (!isCurrent()) return;
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const ct = res.headers.get("content-type") || "";
      if (!ct.includes("multipart/x-mixed-replace")) throw new Error(`not MJPEG (${ct})`);

      await readMjpegStream(res.body.getReader(), slot, gen, resetWatchdog);
      needsRecovery = true; // stream ended on its own, so reconnect
    } catch (e) {
      if (!isCurrent()) return;
      if (e.name !== "AbortError" || stalled) {
        console.warn(`Stream ${camIndex}:`, stalled ? "stalled" : e.message);
        needsRecovery = true;
      }
    } finally {
      clearTimeout(stallTimer);
    }
    if (needsRecovery && isCurrent()) recoverSlot(slot, camIndex, gen);
  }

function findMarker(buf, byte2, start = 0) {
  let idx = buf.indexOf(0xff, start);
  while (idx !== -1 && idx < buf.length - 1) {
    if (buf[idx + 1] === byte2) return idx;
    idx = buf.indexOf(0xff, idx + 1);
  }
  return -1;
}

async function readMjpegStream(reader, slot, gen, resetWatchdog) {
  let buffer = new Uint8Array(0);
  let isDecoding = false;
  let pending = null;

  // Newest frame wins: if the decoder is busy, hold the latest instead of dropping it
  const decode = (jpegBytes) => {
    if (isDecoding) {
      pending = jpegBytes;
      return;
    }
    isDecoding = true;
    createImageBitmap(new Blob([jpegBytes], { type: "image/jpeg" }))
      .then((bitmap) => {
        if (slot.gen === gen) {
          if (slot.validImg) slot.validImg.close();
          slot.validImg = bitmap;
          slot.dirty = true;
          slot.retries = 0;
        } else {
          bitmap.close();
        }
      })
      .catch(() => {})
      .finally(() => {
        isDecoding = false;
        if (pending) {
          const next = pending;
          pending = null;
          decode(next);
        }
      });
  };

  try {
    while (slot.gen === gen) {
      const { done, value } = await reader.read();
      if (done || slot.gen !== gen) break;

      const combined = new Uint8Array(buffer.length + value.length);
      combined.set(buffer);
      combined.set(value, buffer.length);
      buffer = combined;

      while (true) {
        const soi = findMarker(buffer, 0xd8, 0);
        if (soi === -1) {
          buffer = new Uint8Array(0);
          break;
        }
        if (soi > 0) buffer = buffer.slice(soi);

        const eoi = findMarker(buffer, 0xd9, 2);
        if (eoi === -1) break;

        const jpegBytes = buffer.slice(0, eoi + 2);
        buffer = buffer.slice(eoi + 2);
        resetWatchdog();
        decode(jpegBytes);
      }

      if (buffer.length > 8 * 1024 * 1024) buffer = new Uint8Array(0);
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

  function setSlotStream(slot, camIndex) {
    stopSlotPolling(slot);
    slot.camIndex = camIndex;
    slot.gen++;
    slot.retries = 0;
    fetchStreamFrame(slot, camIndex, slot.gen);
  }
let lockCam0Top = false;

function pickDistinctStreamPair(prevBase, prevTop) {
  const pool = Array.from({ length: TOTAL_STREAMS }, (_, i) => i);

  if (lockCam0Top) {
    const basePool = pool.filter((i) => i !== 0);
    let baseIdx = basePool[Math.floor(Math.random() * basePool.length)];
    if (baseIdx === prevBase && basePool.length > 1) {
      baseIdx = basePool[(basePool.indexOf(baseIdx) + 1) % basePool.length];
    }
    return [baseIdx, 0];
  }

  let baseIdx = pool[Math.floor(Math.random() * pool.length)];
  if (baseIdx === prevBase && pool.length > 1) {
    baseIdx = (baseIdx + 1) % TOTAL_STREAMS;
  }

  const remaining = pool.filter((i) => i !== baseIdx);
  let topIdx = remaining[Math.floor(Math.random() * remaining.length)];
  if (topIdx === prevTop && remaining.length > 1) {
    topIdx = remaining[(remaining.indexOf(topIdx) + 1) % remaining.length];
  }

  return [baseIdx, topIdx];
}


  function getRandomIntervalMs(minSec, maxSec) {
    return (minSec + Math.random() * (maxSec - minSec)) * 1000;
  }

  let switchTimer = null;
function switchStreams(forcedBase = null, forcedTop = null) {
  let nextBase = forcedBase;
  let nextTop = forcedTop;

  if (nextBase === null || nextTop === null) {
    [nextBase, nextTop] = pickDistinctStreamPair(baseSlot.camIndex, topSlot.camIndex);
  }

  if (baseSlot.camIndex !== nextBase) {
    setSlotStream(baseSlot, nextBase);
  }

  // Only restart topSlot if its camera index actually changed
  if (topSlot.camIndex !== nextTop) {
    setSlotStream(topSlot, nextTop);
  }

  soundtrack.randomizeColumns();

  clearTimeout(switchTimer);
  switchTimer = setTimeout(() => switchStreams(), getRandomIntervalMs(3, 15), neuralPredictor.reset());
}


    const handleUserInteraction = (e) => {
    soundtrack.start();

    if (e.type === "keydown") {
      const key = e.key.toLowerCase();

      if (key === "n") {
        neuralPredictor.showNeural = true;
        neuralPredictor.reset();
        console.log("Display mode: Neural Network");
        return;
      }
      if (key === "o") {
        neuralPredictor.showNeural = false;
        console.log("Display mode: Original Composited Streams");
        return;
      }
      if (key === "j") {
        lockCam0Top = !lockCam0Top;
        console.log("Lock cam 0 on top:", lockCam0Top);
        if (lockCam0Top && topSlot.camIndex !== 0) {
          const nextBase = baseSlot.camIndex === 0 ? null : baseSlot.camIndex;
          switchStreams(nextBase, nextBase !== null ? 0 : null);
        } else if (!lockCam0Top) {
          switchStreams();
        }
        return;
      }

      // --- Camera Feedback Controls ---
      if (key === "f") {
        feedbackState.enabled = !feedbackState.enabled;
        console.log("Camera feedback:", feedbackState.enabled ? "ON" : "OFF");
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        feedbackState.zoom = Math.max(0.85, feedbackState.zoom - 0.005);
        console.log("Feedback zoom:", feedbackState.zoom.toFixed(3));
        return;
      }
      if (e.key === "ArrowDown") {
        e.preventDefault();
        feedbackState.zoom = Math.min(1.15, feedbackState.zoom + 0.005);
        console.log("Feedback zoom:", feedbackState.zoom.toFixed(3));
        return;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        feedbackState.angle = Math.max(-0.15, feedbackState.angle - 0.004);
        console.log("Feedback angle:", feedbackState.angle.toFixed(3));
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        feedbackState.angle = Math.min(0.15, feedbackState.angle + 0.004);
        console.log("Feedback angle:", feedbackState.angle.toFixed(3));
        return;
      }
      if (key === "[") {
        feedbackState.amount = Math.max(0.0, feedbackState.amount - 0.05);
        feedbackState.enabled = feedbackState.amount > 0;
        console.log("Feedback intensity:", feedbackState.amount.toFixed(2));
        return;
      }
      if (key === "]") {
        feedbackState.amount = Math.min(0.85, feedbackState.amount + 0.05);
        feedbackState.enabled = true;
        console.log("Feedback intensity:", feedbackState.amount.toFixed(2));
        return;
      }
      if (key === "r") {
        feedbackState.zoom = 0.985;
        feedbackState.angle = 0.008;
        feedbackState.amount = 0.42;
        feedbackState.enabled = true;
        console.log("Feedback reset to defaults");
        return;
      }
    }

    // Clicking or pressing Space/Enter switches camera streams
    switchStreams();
    soundtrack.start();
  };

  document.addEventListener("click", handleUserInteraction, { capture: true });
  document.addEventListener("keydown", handleUserInteraction, { capture: true });

  switchStreams();
  soundtrack.start();

  // ==========================================================================
  // 5. Main Render, Neural Prediction & Audio Extraction Loop
  // ==========================================================================

  let firstImageLoaded = false;

  function uploadStreamBitmap(bitmap, targetTex) {
    if (!bitmap) return;

    const nw = bitmap.width;
    const nh = bitmap.height;
    if (nw === 0 || nh === 0) return;

    try {
      if (nw >= STREAM_WIDTH && nh >= STREAM_HEIGHT) {
        const originX = Math.floor((nw - STREAM_WIDTH) / 2);
        const originY = Math.floor((nh - STREAM_HEIGHT) / 2);

        device.queue.copyExternalImageToTexture(
          { source: bitmap, origin: [originX, originY] },
          { texture: targetTex },
          [STREAM_WIDTH, STREAM_HEIGHT]
        );
      } else {
        const scale = Math.max(STREAM_WIDTH / nw, STREAM_HEIGHT / nh);
        const sw = STREAM_WIDTH / scale;
        const sh = STREAM_HEIGHT / scale;
        const sx = (nw - sw) / 2;
        const sy = (nh - sh) / 2;

        cropCtx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, STREAM_WIDTH, STREAM_HEIGHT);
        device.queue.copyExternalImageToTexture(
          { source: cropCanvas },
          { texture: targetTex },
          [STREAM_WIDTH, STREAM_HEIGHT]
        );
      }

      if (!firstImageLoaded) {
        firstImageLoaded = true;
        neuralPredictor.needsReseed = true;
      }
    } catch (e) {
      console.warn("Stream upload failed:", e);
    }
  }




  function render() {
    try {
      renderFrame();
    } catch (e) {
      console.error("Render error:", e);
      requestAnimationFrame(render);
    }
  }

  function renderFrame() {

    // Inside render()n
let uploadedThisFrame = false;

    if (baseSlot.dirty && baseSlot.validImg) {
      uploadStreamBitmap(baseSlot.validImg, baseStreamTex);
      baseSlot.dirty = false;
      uploadedThisFrame = true;
    }
    if (topSlot.dirty && topSlot.validImg) {
      uploadStreamBitmap(topSlot.validImg, topStreamTex);
      topSlot.dirty = false;
      uploadedThisFrame = true;
    }


  


    const canvasAspect = canvas.width / canvas.height;
    const croppedStreamAspect = STREAM_WIDTH / (STREAM_HEIGHT * 0.95);

    uniformData[0] = canvasAspect;
    uniformData[1] = croppedStreamAspect;
    uniformData[2] = croppedStreamAspect;
    device.queue.writeBuffer(uniformBuffer, 0, uniformData);

    displayUniformData[0] = neuralPredictor.showNeural ? 1.0 : 0.0;
    device.queue.writeBuffer(displayUniformBuffer, 0, displayUniformData);

    const commandEncoder = device.createCommandEncoder();
    const currentTexture = context.getCurrentTexture();

    // 1. Render composited dual streams (with blue chroma key on top layer) into `sceneTex`
    const renderPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: sceneTex.createView(),
          clearValue: { r: 19 / 255, g: 18 / 255, b: 20 / 255, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    renderPass.setPipeline(pipeline);
    renderPass.setBindGroup(0, bindGroup);
    renderPass.draw(4);
    renderPass.end();

    // 2. Train 1 KB Shared-Weight ConvNet online and predict next frame
    neuralPredictor.step(commandEncoder, sceneTex, !uploadedThisFrame);

    // 3. Output either 100% pure Neural Network ('N') or 100% Original ('O') into `finalTex`
    const displayPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: currentTexture.createView(),
          clearValue: { r: 19 / 255, g: 18 / 255, b: 20 / 255, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    displayPass.setPipeline(displayPipeline);
    displayPass.setBindGroup(0, displayBindGroup);
    displayPass.draw(4);
    displayPass.end();

    const audioTex = neuralPredictor.showNeural
      ? neuralPredictor.predOutTex
      : sceneTex;
    soundtrack.encodeSample(commandEncoder, audioTex);

        device.queue.submit([commandEncoder.finish()]);
    soundtrack.readSamples();

    // Wait for the GPU to finish current work before requesting the next frame
    // This prevents command-queue pileups that freeze clicks & console logs
    device.queue.onSubmittedWorkDone().then(
      () => requestAnimationFrame(render),
      () => requestAnimationFrame(render)
    );
  }
requestAnimationFrame(render);

}

init();