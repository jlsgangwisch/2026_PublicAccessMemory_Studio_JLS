// ============================================================================
// 1. WebGPU Compute Sampler & Musical AudioContext Graph
// ============================================================================

const opticalComputeWGSL = /* wgsl */ `
@group(0) @binding(0) var inputTex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> audioOut: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(inputTex);
  let y = id.x;

  if (y >= dims.y) {
    return;
  }

  let midX = dims.x / 2u;
  let color = textureLoad(inputTex, vec2<u32>(midX, y), 0);

  // Rec. 709 perceived luminance
  let luminance = dot(color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
  audioOut[y] = (luminance * 2.0) - 1.0;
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
  }

  async start() {
    if (!this.audioCtx) {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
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
      highPass.frequency.value = 45;

      // Dynamic Warm Low-Pass Filter
      this.lowPassFilter = this.audioCtx.createBiquadFilter();
      this.lowPassFilter.type = "lowpass";
      this.lowPassFilter.frequency.value = 950;
      this.lowPassFilter.Q.value = 2.2;

      // Ambient Stereo Echo / Delay Loop
      const delay = this.audioCtx.createDelay(2.0);
      delay.delayTime.value = 0.375;

      const feedback = this.audioCtx.createGain();
      feedback.gain.value = 0.42;

      const wetGain = this.audioCtx.createGain();
      wetGain.gain.value = 0.38;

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
    const byteSize = height * Float32Array.BYTES_PER_ELEMENT;

    this.storageBuffer = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.readbackBuffer = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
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
      height * Float32Array.BYTES_PER_ELEMENT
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
const convInferFragmentWGSL = /* wgsl */ `
struct NNParams {
  width: u32,
  height: u32,
  learningRate: f32,
  frameCount: u32,
};

@group(0) @binding(0) var<uniform> params: NNParams;
@group(0) @binding(1) var prev2Tex: texture_2d<f32>;
@group(0) @binding(2) var prev1Tex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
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
  out.position = vec4<f32>(pos[vertexIndex], 0.0, 1.0);
  return out;
}

fn loadClamped(tex: texture_2d<f32>, coord: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
  let c = clamp(coord, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(tex, vec2<u32>(c), 0).rgb;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(i32(params.width), i32(params.height));
  let pos = clamp(vec2<i32>(in.position.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  let currCenter = loadClamped(prev1Tex, pos, dims);

  var x: array<f32, 18>;
  var idx = 0u;
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let samplePos = pos + vec2<i32>(dx, dy);
      let c1 = loadClamped(prev1Tex, samplePos, dims);
      let c2 = loadClamped(prev2Tex, samplePos, dims);
      let delta = c1 - c2;

      let lumaDiff = dot(delta, vec3<f32>(0.299, 0.587, 0.114));
      let lumaCurr = dot(c1, vec3<f32>(0.299, 0.587, 0.114));
      x[idx] = lumaDiff * 2.0;
      x[idx + 9u] = lumaCurr - 0.5;
      idx = idx + 1u;
    }
  }

  var h: array<f32, 12>;
  for (var j = 0u; j < 12u; j = j + 1u) {
    var sum = weights[216u + j];
    for (var i = 0u; i < 18u; i = i + 1u) {
      sum += x[i] * weights[i * 12u + j];
    }
    h[j] = tanh(sum);
  }

  var outDelta: array<f32, 3>;
  for (var k = 0u; k < 3u; k = k + 1u) {
    var sum = weights[264u + k];
    for (var j = 0u; j < 12u; j = j + 1u) {
      sum += h[j] * weights[228u + j * 3u + k];
    }
    outDelta[k] = clamp(sum, -0.5, 0.5);
  }

  let predictedColor = clamp(
    currCenter + vec3<f32>(outDelta[0], outDelta[1], outDelta[2]),
    vec3<f32>(0.0),
    vec3<f32>(1.0)
  );

  return vec4<f32>(predictedColor, 1.0);
}
`;

const convTrainComputeWGSL = /* wgsl */ `
struct NNParams {
  width: u32,
  height: u32,
  learningRate: f32,
  frameCount: u32,
};

@group(0) @binding(0) var<uniform> params: NNParams;
@group(0) @binding(1) var prev2Tex: texture_2d<f32>;
@group(0) @binding(2) var prev1Tex: texture_2d<f32>;
@group(0) @binding(3) var lastPredTex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> weights: array<f32>;

fn loadClamped(tex: texture_2d<f32>, coord: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
  let c = clamp(coord, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(tex, vec2<u32>(c), 0).rgb;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x > 0u || params.frameCount <= 2u) {
    return;
  }

  let dims = vec2<i32>(i32(params.width), i32(params.height));
  let stepX = max(1, dims.x / 16);
  let stepY = max(1, dims.y / 9);
  let lr = params.learningRate / 144.0;

  for (var sy = stepY / 2; sy < dims.y; sy = sy + stepY) {
    for (var sx = stepX / 2; sx < dims.x; sx = sx + stepX) {
      let pos = vec2<i32>(sx, sy);
      let currCenter = loadClamped(prev1Tex, pos, dims);
      let lastPred = loadClamped(lastPredTex, pos, dims);

      var x: array<f32, 18>;
      var idx = 0u;
      for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
          let samplePos = pos + vec2<i32>(dx, dy);
          let c1 = loadClamped(prev1Tex, samplePos, dims);
          let c2 = loadClamped(prev2Tex, samplePos, dims);
          let delta = c1 - c2;

          let lumaDiff = dot(delta, vec3<f32>(0.299, 0.587, 0.114));
          let lumaCurr = dot(c1, vec3<f32>(0.299, 0.587, 0.114));
          x[idx] = lumaDiff * 2.0;
          x[idx + 9u] = lumaCurr - 0.5;
          idx = idx + 1u;
        }
      }

      var h: array<f32, 12>;
      for (var j = 0u; j < 12u; j = j + 1u) {
        var sum = weights[216u + j];
        for (var i = 0u; i < 18u; i = i + 1u) {
          sum += x[i] * weights[i * 12u + j];
        }
        h[j] = tanh(sum);
      }

      let err = array<f32, 3>(
        clamp(currCenter.r - lastPred.r, -0.5, 0.5),
        clamp(currCenter.g - lastPred.g, -0.5, 0.5),
        clamp(currCenter.b - lastPred.b, -0.5, 0.5)
      );

      var dHidden: array<f32, 12>;
      for (var j = 0u; j < 12u; j = j + 1u) {
        var gradSum = 0.0;
        for (var k = 0u; k < 3u; k = k + 1u) {
          let w2Idx = 228u + j * 3u + k;
          let w2Val = weights[w2Idx];
          gradSum += err[k] * w2Val;
          weights[w2Idx] = clamp(w2Val + lr * err[k] * h[j], -2.0, 2.0);
        }
        dHidden[j] = gradSum * (1.0 - h[j] * h[j]);
      }

      for (var k = 0u; k < 3u; k = k + 1u) {
        let b2Idx = 264u + k;
        weights[b2Idx] = clamp(weights[b2Idx] + lr * err[k], -1.0, 1.0);
      }

      for (var j = 0u; j < 12u; j = j + 1u) {
        let b1Idx = 216u + j;
        weights[b1Idx] = clamp(weights[b1Idx] + lr * dHidden[j], -1.0, 1.0);
        for (var i = 0u; i < 18u; i = i + 1u) {
          let w1Idx = i * 12u + j;
          weights[w1Idx] = clamp(weights[w1Idx] + lr * dHidden[j] * x[i], -2.0, 2.0);
        }
      }
    }
  }
}
`;

// Blit/Downsample via standard Render Pass (avoids storageTexture format limits)
const blitRenderWGSL = /* wgsl */ `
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
    this.gridWidth = options.width ?? 160;
    this.gridHeight = options.height ?? 90;
    this.learningRate = options.learningRate ?? 0.25;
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

    this.framePrev2Tex = makeGridTex();
    this.framePrev1Tex = makeGridTex();
    this.lastPredTex = makeGridTex();
    this.predOutTex = makeGridTex();

    // 267 shared floats (~1.06 KB total)
    const totalFloats = 267;
    const initWeights = new Float32Array(totalFloats);
    for (let i = 0; i < totalFloats; i++) {
      const s = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
      const rand = s - Math.floor(s);
      initWeights[i] = (rand - 0.5) * 0.25;
    }

    this.weightsBuffer = this.device.createBuffer({
      size: initWeights.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.weightsBuffer, 0, initWeights);

    this.paramsBuffer = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.inferBindGroup = this.device.createBindGroup({
      layout: this.inferPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: this.framePrev2Tex.createView() },
        { binding: 2, resource: this.framePrev1Tex.createView() },
        { binding: 3, resource: { buffer: this.weightsBuffer } },
      ],
    });

    this.trainBindGroup = this.device.createBindGroup({
      layout: this.trainPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: this.framePrev2Tex.createView() },
        { binding: 2, resource: this.framePrev1Tex.createView() },
        { binding: 3, resource: this.lastPredTex.createView() },
        { binding: 4, resource: { buffer: this.weightsBuffer } },
      ],
    });
  }

  step(commandEncoder, sceneTex) {
    const w = this.gridWidth;
    const h = this.gridHeight;

    commandEncoder.copyTextureToTexture(
      { texture: this.framePrev1Tex },
      { texture: this.framePrev2Tex },
      [w, h]
    );
    commandEncoder.copyTextureToTexture(
      { texture: this.predOutTex },
      { texture: this.lastPredTex },
      [w, h]
    );

    // Downsample `sceneTex` -> `framePrev1Tex` via Render Pass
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

    const paramData = new ArrayBuffer(16);
    const u32View = new Uint32Array(paramData);
    const f32View = new Float32Array(paramData);
    u32View[0] = w;
    u32View[1] = h;
    f32View[2] = this.learningRate;
    u32View[3] = this.frameCount;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, paramData);

    // Pass 1: Train shared ConvNet weights on 144 spatial patches
    const trainPass = commandEncoder.beginComputePass();
    trainPass.setPipeline(this.trainPipeline);
    trainPass.setBindGroup(0, this.trainBindGroup);
    trainPass.dispatchWorkgroups(1);
    trainPass.end();

    // Pass 2: Infer next frame into `predOutTex` via Render Pass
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
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
  });

  const soundtrack = new WebGPUOpticalSoundtrack(device, {
    gain: 0.65,
    workletUrl: "./scripts/optical-worklet.js",
  });

  const neuralPredictor = new WebGPUNeuralPredictor(device, {
    width: 160,
    height: 90,
    learningRate: 0.25,
    showNeural: true, // 'N' = pure un-tinted neural output, 'O' = original composited streams
  });

  // Dual-Stream Compositor with Blue-Screen Chroma Key on the Top Layer
  const shaderModule = device.createShaderModule({
    code: `
      struct Uniforms {
        canvasAspect: f32,
        baseStreamAspect: f32,
        topStreamAspect: f32,
        keyThreshold: f32,
        bgColor: vec3<f32>,
        keySoftness: f32,
      };

      @group(0) @binding(0) var<uniform> u: Uniforms;
      @group(0) @binding(1) var mediaSampler: sampler;
      @group(0) @binding(2) var baseStreamTex: texture_2d<f32>;
      @group(0) @binding(3) var topStreamTex: texture_2d<f32>;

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

      // Computes alpha mask where blue-dominant pixels become transparent (0.0)
      fn blueKeyAlpha(rgb: vec3<f32>, threshold: f32, softness: f32) -> f32 {
        let maxOther = max(rgb.r, rgb.g);
        let blueness = rgb.b - maxOther;
        return 1.0 - smoothstep(threshold, threshold + softness, blueness);
      }

      @fragment
      fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
        let bg = vec4<f32>(u.bgColor, 1.0);

        // 1. Bottom Layer (Base Stream)
        var baseUV = containUV(in.uv, u.canvasAspect, u.baseStreamAspect);
        baseUV.y += 0.025;
        let baseSample = textureSample(baseStreamTex, mediaSampler, baseUV);
        var baseColor = bg.rgb;
        if (baseUV.x >= 0.0 && baseUV.x <= 1.0 && baseUV.y >= 0.05 && baseUV.y <= 1.0) {
          baseColor = baseSample.rgb;
        }

        // 2. Top Layer (Overlay Stream with Blue Chroma Key)
        var topUV = containUV(in.uv, u.canvasAspect, u.topStreamAspect);
        topUV.y += 0.025;
        let topSample = textureSample(topStreamTex, mediaSampler, topUV);
        var topAlpha = 0.0;
        if (topUV.x >= 0.0 && topUV.x <= 1.0 && topUV.y >= 0.05 && topUV.y <= 1.0) {
          topAlpha = blueKeyAlpha(topSample.rgb, u.keyThreshold, u.keySoftness);
        }

        let composited = mix(baseColor, topSample.rgb, topAlpha);
        return vec4<f32>(composited, 1.0);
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

      @fragment
      fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
        let baseColor = textureSample(baseSceneTex, linearSampler, in.uv).rgb;
        let predColor = textureSample(neuralPredTex, linearSampler, in.uv).rgb;

        let selector = step(0.5, display.showNeural);
        let outColor = mix(baseColor, predColor, selector);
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
  const uniformData = new Float32Array(8);
  uniformData[3] = 0.08; // Blue key threshold (tune 0.04–0.20 as needed)
  uniformData[4] = 19 / 255;
  uniformData[5] = 18 / 255;
  uniformData[6] = 20 / 255;
  uniformData[7] = 0.14; // Blue key edge softness

  const uniformBuffer = device.createBuffer({
    size: uniformData.byteLength,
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

  let baseStreamTex = createMediaTexture(1, 1);
  let topStreamTex = createMediaTexture(1, 1);
  let baseTexSize = { w: 1, h: 1 };
  let topTexSize = { w: 1, h: 1 };
  let bindGroup = null;

  function rebuildBindGroup() {
    bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: sampler },
        { binding: 2, resource: baseStreamTex.createView() },
        { binding: 3, resource: topStreamTex.createView() },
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
  // 4. Dual Stream Slot Management & Polling (7 Remote Streams)
  // ==========================================================================

  const WORKER_BASE_URL = "https://stream0.jgang1.workers.dev/";
  const TOTAL_STREAMS = 7;

  const STREAM_POLL_INTERVALS = {
    0: 15000,
    1: 15000,
    2: 15000,
    3: 1000,
    4: 15000,
    5: 15000,
    6: 15000,
  };

  function createStreamSlot(existingImg = null) {
    const imgEl = existingImg || new Image();
    imgEl.crossOrigin = "anonymous";

    const preloader = new Image();
    preloader.crossOrigin = "anonymous";

    return {
      img: imgEl,
      preloader,
      camIndex: -1,
      pollTimer: null,
      isPollingInFlight: false,
    };
  }

  // Reuse `#streamImg` from DOM if present for the base layer, and create an offscreen Image for the top layer
  const baseSlot = createStreamSlot(document.getElementById("streamImg"));
  const topSlot = createStreamSlot();

  function stopSlotPolling(slot) {
    if (slot.pollTimer) {
      clearTimeout(slot.pollTimer);
      slot.pollTimer = null;
    }
    slot.isPollingInFlight = false;
    slot.preloader.onload = null;
    slot.preloader.onerror = null;
  }

  function scheduleSlotPoll(slot, camIndex) {
    const interval = STREAM_POLL_INTERVALS[camIndex] || 15000;
    if (!interval || slot.camIndex !== camIndex) return;

    slot.pollTimer = setTimeout(() => {
      if (slot.camIndex !== camIndex || slot.isPollingInFlight) return;

      slot.isPollingInFlight = true;
      const nextUrl = `${WORKER_BASE_URL}?cam=${camIndex}&t=${Date.now()}`;

      slot.preloader.onload = () => {
        slot.isPollingInFlight = false;
        if (slot.camIndex === camIndex) {
          slot.img.src = nextUrl;
          scheduleSlotPoll(slot, camIndex);
        }
      };

      slot.preloader.onerror = () => {
        slot.isPollingInFlight = false;
        if (slot.camIndex === camIndex) {
          scheduleSlotPoll(slot, camIndex);
        }
      };

      slot.preloader.src = nextUrl;
    }, interval);
  }

  function attachSlotErrorHandler(slot) {
    slot.img.addEventListener("error", () => {
      const failedCam = slot.camIndex;
      if (failedCam >= 0 && failedCam < TOTAL_STREAMS) {
        stopSlotPolling(slot);
        setTimeout(() => {
          if (slot.camIndex === failedCam) {
            slot.img.src = `${WORKER_BASE_URL}?cam=${failedCam}&t=${Date.now()}`;
            scheduleSlotPoll(slot, failedCam);
          }
        }, 1500);
      }
    });
  }

  attachSlotErrorHandler(baseSlot);
  attachSlotErrorHandler(topSlot);

  function setSlotStream(slot, camIndex) {
    stopSlotPolling(slot);
    slot.camIndex = camIndex;
    slot.img.src = `${WORKER_BASE_URL}?cam=${camIndex}&t=${Date.now()}`;
    scheduleSlotPoll(slot, camIndex);
  }

  function pickDistinctStreamPair(prevBase, prevTop) {
    const pool = Array.from({ length: TOTAL_STREAMS }, (_, i) => i);
    // Avoid repeating the exact same pair if possible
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

    setSlotStream(baseSlot, nextBase);
    setSlotStream(topSlot, nextTop);

    clearTimeout(switchTimer);
    switchTimer = setTimeout(() => switchStreams(), getRandomIntervalMs(40, 260));
  }

  const handleUserInteraction = (e) => {
    soundtrack.start();

    if (e.type === "keydown") {
      const key = e.key.toLowerCase();
      if (key === "n") {
        neuralPredictor.showNeural = true;
        console.log("Display mode: Neural Network (pure, un-tinted)");
        return;
      }
      if (key === "o") {
        neuralPredictor.showNeural = false;
        console.log("Display mode: Original Composited Streams");
        return;
      }
    }

    switchStreams();
  };
  document.addEventListener("click", handleUserInteraction, { capture: true });
  document.addEventListener("keydown", handleUserInteraction, { capture: true });

  // Start immediately with two distinct streams
  switchStreams();

  // ==========================================================================
  // 5. Main Render, Neural Prediction & Audio Extraction Loop
  // ==========================================================================

  function uploadStreamImage(imgEl, currentTex, currentSize) {
    let tex = currentTex;
    let size = currentSize;
    let updated = false;

    if (imgEl.complete && imgEl.naturalWidth > 0) {
      if (imgEl.naturalWidth !== size.w || imgEl.naturalHeight !== size.h) {
        tex.destroy();
        tex = createMediaTexture(imgEl.naturalWidth, imgEl.naturalHeight);
        size = { w: imgEl.naturalWidth, h: imgEl.naturalHeight };
        updated = true;
      }
      try {
        device.queue.copyExternalImageToTexture(
          { source: imgEl },
          { texture: tex },
          [imgEl.naturalWidth, imgEl.naturalHeight]
        );
      } catch (e) {}
    }

    return { tex, size, updated };
  }

  function render() {
    const baseRes = uploadStreamImage(baseSlot.img, baseStreamTex, baseTexSize);
    baseStreamTex = baseRes.tex;
    baseTexSize = baseRes.size;

    const topRes = uploadStreamImage(topSlot.img, topStreamTex, topTexSize);
    topStreamTex = topRes.tex;
    topTexSize = topRes.size;

    if (baseRes.updated || topRes.updated) {
      rebuildBindGroup();
    }

    const canvasAspect = canvas.width / canvas.height;
    const baseStreamAspect =
      baseSlot.img.naturalWidth && baseSlot.img.naturalHeight
        ? baseSlot.img.naturalWidth / (baseSlot.img.naturalHeight * 0.95)
        : canvasAspect;
    const topStreamAspect =
      topSlot.img.naturalWidth && topSlot.img.naturalHeight
        ? topSlot.img.naturalWidth / (topSlot.img.naturalHeight * 0.95)
        : canvasAspect;

    uniformData[0] = canvasAspect;
    uniformData[1] = baseStreamAspect;
    uniformData[2] = topStreamAspect;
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
    neuralPredictor.step(commandEncoder, sceneTex);

    // 3. Output either 100% pure Neural Network ('N') or 100% Original ('O') into `finalTex`
    const displayPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: finalTex.createView(),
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

    // 4. Sample the center column of `finalTex` for the pentatonic optical soundtrack
    soundtrack.encodeSample(commandEncoder, finalTex);

    // 5. Copy `finalTex` to the visible swap-chain canvas
    commandEncoder.copyTextureToTexture(
      { texture: finalTex },
      { texture: currentTexture },
      [canvas.width, canvas.height]
    );

    device.queue.submit([commandEncoder.finish()]);
    soundtrack.readSamples();

    requestAnimationFrame(render);
  }

  requestAnimationFrame(render);
}

init();
