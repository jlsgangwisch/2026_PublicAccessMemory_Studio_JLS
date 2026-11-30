// ============================================================================
// 1. Optical Soundtrack AudioWorklet & WebGPU Compute Sampler
// ============================================================================

/**
 * Custom AudioWorkletProcessor that runs on a dedicated high-priority audio thread.
 * It receives vertical columns of pixel luminance values from the main thread
 * and resamples them into a continuous audio waveform at the AudioContext sample rate.
 */
const workletCode = `
class OpticalSoundtrackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // Buffer holding the current vertical column of normalized brightness samples
    this.samples = new Float32Array(128);
    // Floating-point read cursor within the current pixel column
    this.readIndex = 0;
    // Playback step size used to stretch/compress one frame's height over ~1/60s
    this.step = 1;

    // Receive new pixel column arrays transferred from the main thread
    this.port.onmessage = (event) => {
      const newColumn = event.data;
      if (newColumn && newColumn.length > 0) {
        this.samples = newColumn;
        this.readIndex = 0;
        // Calculate how many audio samples occur in one 60Hz video frame
        const expectedSamplesPerFrame = sampleRate / 60;
        // Map the entire vertical pixel column across that single frame duration
        this.step = this.samples.length / expectedSamplesPerFrame;
      }
    };
  }

  process(inputs, outputs) {
    const output = outputs[0]?.[0];
    if (!output) return true;

    const len = this.samples.length;
    for (let i = 0; i < output.length; i++) {
      // Linearly interpolate between adjacent pixels for smoother audio output
      const idx0 = Math.floor(this.readIndex) % len;
      const idx1 = (idx0 + 1) % len;
      const frac = this.readIndex - Math.floor(this.readIndex);

      output[i] = this.samples[idx0] * (1 - frac) + this.samples[idx1] * frac;

      // Advance read position and wrap around if frame update is delayed
      this.readIndex += this.step;
      if (this.readIndex >= len) this.readIndex %= len;
    }
    return true;
  }
}
registerProcessor('optical-soundtrack-processor', OpticalSoundtrackProcessor);
`;

/**
 * WGSL Compute Shader that samples the exact vertical center column (midX)
 * of the offscreen rendered texture and converts pixel brightness to audio samples.
 */
const opticalComputeWGSL = /* wgsl */ `
@group(0) @binding(0) var inputTex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> audioOut: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(inputTex);
  let y = id.x;

  // Guard against out-of-bounds threads when height is not a multiple of 64
  if (y >= dims.y) {
    return;
  }

  // Sample the pixel at the horizontal center of the frame for row y
  let midX = dims.x / 2u;
  let color = textureLoad(inputTex, vec2<u32>(midX, y), 0);

  // Calculate Rec. 709 perceived luminance in range [0.0, 1.0]
  let luminance = dot(color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));

  // Map brightness [0.0, 1.0] to bipolar audio amplitude [-1.0, 1.0]
  audioOut[y] = (luminance * 2.0) - 1.0;
}
`;

/**
 * Manages the WebGPU compute pipeline, GPU-to-CPU buffer readback,
 * and Web Audio API AudioContext graph for the optical soundtrack.
 */
class WebGPUOpticalSoundtrack {
  constructor(device, options = {}) {
    this.device = device;
    this.gainValue = options.gain ?? 0.5;
    this.useHighPass = options.highPass ?? true;

    this.audioCtx = null;
    this.workletNode = null;
    this.isRunning = false;
    this.isStarting = false;
    this.isMapping = false;

    this.pipeline = null;
    this.storageBuffer = null;
    this.readbackBuffer = null;
    this.currentHeight = 0;
  }

  /**
   * Synchronously creates and resumes the AudioContext directly inside the user
   * gesture call stack before any `await`, preventing browser autoplay blocks.
   */
  async start() {
    // 1. Create AudioContext synchronously during the user click/keydown
    if (!this.audioCtx) {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }

    // 2. Immediately call resume() without awaiting anything beforehand
    if (this.audioCtx.state === "suspended") {
      this.audioCtx.resume();
    }

    if (this.isRunning || this.isStarting) return;
    this.isStarting = true;

    try {
      this._initComputePipeline();

      // Load the inline AudioWorklet processor via a temporary Blob URL
      const blob = new Blob([workletCode], { type: "application/javascript" });
      const url = URL.createObjectURL(blob);
      await this.audioCtx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);

      this.workletNode = new AudioWorkletNode(
        this.audioCtx,
        "optical-soundtrack-processor"
      );

      // Master output gain control
      const gainNode = this.audioCtx.createGain();
      gainNode.gain.value = this.gainValue;

      // Optionally insert a 20Hz high-pass filter to eliminate DC offset
      // caused by solid/static brightness frames
      if (this.useHighPass) {
        const filter = this.audioCtx.createBiquadFilter();
        filter.type = "highpass";
        filter.frequency.value = 20;
        this.workletNode.connect(filter);
        filter.connect(gainNode);
      } else {
        this.workletNode.connect(gainNode);
      }

      gainNode.connect(this.audioCtx.destination);
      this.isRunning = true;
    } catch (err) {
      console.error("Failed to start AudioContext:", err);
    } finally {
      this.isStarting = false;
    }
  }

  /**
   * Compiles the WGSL compute shader and creates the WebGPU compute pipeline.
   */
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

  /**
   * Allocates or resizes GPU storage and CPU-mappable readback buffers
   * whenever the scene texture's vertical resolution changes.
   */
  _ensureBuffers(height) {
    if (this.currentHeight === height && this.storageBuffer) return;

    if (this.storageBuffer) this.storageBuffer.destroy();
    if (this.readbackBuffer) this.readbackBuffer.destroy();

    this.currentHeight = height;
    const byteSize = height * Float32Array.BYTES_PER_ELEMENT;

    // GPU-side buffer written to by the compute shader
    this.storageBuffer = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    // Staging buffer readable by JavaScript on the CPU
    this.readbackBuffer = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Encodes the compute pass to sample the center column of `texture`
   * and schedules a copy from the GPU storage buffer to the readback buffer.
   */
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

  /**
   * Asynchronously maps the readback buffer to CPU memory, copies the samples,
   * and transfers the buffer to the AudioWorklet thread with zero-copy transferables.
   */
  async readSamples() {
    if (!this.isRunning || this.isMapping || !this.readbackBuffer) return;

    this.isMapping = true;
    try {
      await this.readbackBuffer.mapAsync(GPUMapMode.READ);
      const mappedRange = this.readbackBuffer.getMappedRange();
      const audioBuffer = new Float32Array(mappedRange.slice(0));
      this.readbackBuffer.unmap();

      if (this.workletNode) {
        this.workletNode.port.postMessage(audioBuffer, [audioBuffer.buffer]);
      }
    } finally {
      this.isMapping = false;
    }
  }
}

// ============================================================================
// 2. Main Application Initialization & Render Loop
// ============================================================================

async function init() {
  const canvas = document.getElementById("glcanvas");
  const video = document.getElementById("bgVideo");
  const img = document.getElementById("streamImg");

  // Ensure CORS is enabled on the stream image before assigning any src URL
  // so copyExternalImageToTexture does not throw a SecurityError
  img.crossOrigin = "anonymous";

  if (!navigator.gpu) {
    console.error("WebGPU is not supported in this browser.");
    return;
  }

  // Request WebGPU adapter, logical device, and configure the swap chain
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu");
  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();

  context.configure({
    device,
    format: presentationFormat,
    alphaMode: "opaque",
    // COPY_DST allows copying our offscreen scene texture to the visible canvas
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
  });

  // Instantiate the optical soundtrack synthesizer
  const soundtrack = new WebGPUOpticalSoundtrack(device, {
    gain: 0.45,
    highPass: true,
  });

  // Render shader: draws a full-screen quad and handles aspect-ratio fitting
  // for both the local video and the remote camera streams
  const shaderModule = device.createShaderModule({
    code: `
      struct Uniforms {
        showStream: f32,
        canvasAspect: f32,
        videoAspect: f32,
        streamAspect: f32,
        bgColor: vec3<f32>,
      };

      @group(0) @binding(0) var<uniform> u: Uniforms;
      @group(0) @binding(1) var mediaSampler: sampler;
      @group(0) @binding(2) var videoTex: texture_2d<f32>;
      @group(0) @binding(3) var streamTex: texture_2d<f32>;

      struct VertexOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) uv: vec2<f32>,
      };

      // Full-screen triangle-strip quad vertex shader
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
        // Flip Y so UV (0,0) corresponds to top-left of textures
        out.uv = vec2<f32>(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
        return out;
      }

      // Standard "contain" UV scaling with letterboxing/pillarboxing
      fn containUV(uv: vec2<f32>, canvasAspect: f32, mediaAspect: f32) -> vec2<f32> {
        var scale = vec2<f32>(1.0, 1.0);
        if (canvasAspect > mediaAspect) {
          scale.x = mediaAspect / canvasAspect;
        } else {
          scale.y = canvasAspect / mediaAspect;
        }
        return (uv - 0.5) / scale + 0.5;
      }

      // Scales the webcam stream to match the exact rendered width of the local video
      fn matchVideoWidthUV(uv: vec2<f32>, canvasAspect: f32, videoAspect: f32, streamAspect: f32) -> vec2<f32> {
        var videoScale = vec2<f32>(1.0, 1.0);
        if (canvasAspect > videoAspect) {
          videoScale.x = videoAspect / canvasAspect;
        } else {
          videoScale.y = canvasAspect / videoAspect;
        }

        var streamScale: vec2<f32>;
        streamScale.x = videoScale.x;
        streamScale.y = (streamScale.x * canvasAspect) / streamAspect;

        return (uv - 0.5) / streamScale + 0.5;
      }

      @fragment
      fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
        let vidUV = containUV(in.uv, u.canvasAspect, u.videoAspect);
        var strUV = matchVideoWidthUV(in.uv, u.canvasAspect, u.videoAspect, u.streamAspect);
        // Shift Y slightly to crop the top 5% (hiding camera OSD timestamp bars)
        strUV.y += 0.025;

        let vidColor = textureSample(videoTex, mediaSampler, vidUV);
        let strColor = textureSample(streamTex, mediaSampler, strUV);
        let bg = vec4<f32>(u.bgColor, 1.0);

        if (u.showStream < 0.5) {
          // Render local video inside its contained bounds
          if (vidUV.x < 0.0 || vidUV.x > 1.0 || vidUV.y < 0.0 || vidUV.y > 1.0) {
            return bg;
          }
          return vidColor;
        } else {
          // Render remote stream with top 5% cropped out
          if (strUV.x < 0.0 || strUV.x > 1.0 || strUV.y < 0.05 || strUV.y > 1.0) {
            return bg;
          }
          return strColor;
        }
      }
    `,
  });

  const pipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: {
      module: shaderModule,
      entryPoint: "vs_main",
    },
    fragment: {
      module: shaderModule,
      entryPoint: "fs_main",
      targets: [{ format: presentationFormat }],
    },
    primitive: {
      topology: "triangle-strip",
    },
  });

  // 32-byte aligned uniform buffer (8 floats; vec3<f32> requires 16-byte alignment)
  const uniformData = new Float32Array(8);
  uniformData[4] = 19 / 255; // bgColor.r (#131214)
  uniformData[5] = 18 / 255; // bgColor.g
  uniformData[6] = 20 / 255; // bgColor.b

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

  /**
   * Helper to allocate an RGBA8 WebGPU texture initialized to transparent black.
   */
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

  let videoTex = createMediaTexture(1, 1);
  let streamTex = createMediaTexture(1, 1);
  let videoTexSize = { w: 1, h: 1 };
  let streamTexSize = { w: 1, h: 1 };
  let bindGroup = null;

  /**
   * Rebuilds the render bind group whenever video or stream textures are recreated.
   */
  function rebuildBindGroup() {
    bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: sampler },
        { binding: 2, resource: videoTex.createView() },
        { binding: 3, resource: streamTex.createView() },
      ],
    });
  }
  rebuildBindGroup();

  // Offscreen render target texture: guaranteed to support TEXTURE_BINDING
  // for the compute shader (unlike swap-chain textures on many GPUs/browsers)
  let sceneTex = null;

  function createSceneTexture(width, height) {
    if (sceneTex) sceneTex.destroy();
    sceneTex = device.createTexture({
      size: [width, height],
      format: presentationFormat,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
  }

  // Keep canvas backing resolution and offscreen scene texture matched to devicePixelRatio
  function resize() {
    canvas.width = Math.max(1, Math.floor(window.innerWidth * window.devicePixelRatio));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * window.devicePixelRatio));
    createSceneTexture(canvas.width, canvas.height);
  }
  window.addEventListener("resize", resize);
  resize();

  // Attempt playback of the local background video when ready
  function ensureVideoPlaying() {
    if (video.paused) {
      video.play().catch(() => {});
    }
  }
  video.addEventListener("canplay", ensureVideoPlaying);

  // ==========================================================================
  // 3. Unified Input Pool & Stream Polling Management
  // ==========================================================================

  // Indices 0–6 are remote Worker streams; index 7 is the local <video>
  const WORKER_BASE_URL = "https://stream0.jgang1.workers.dev/";
  const TOTAL_STREAMS = 7;
  const VIDEO_INDEX = TOTAL_STREAMS; // 7
  const TOTAL_INPUTS = TOTAL_STREAMS + 1; // 8 total inputs

  // Per-camera polling intervals (ms) for cameras that serve static snapshots or stall
  const STREAM_POLL_INTERVALS = {
    0: 15000, // mystic-river-mouth: reconnect every 15s if stalled
    1: 15000, // nyc-trucks: reconnect every 15s if stalled
    2: 15000, // nyc-exercise-bike: reconnect every 15s if stalled
    3: 1000,  // nyc-roof-trees (nph-jpeg.cgi?0): poll every 1s for smooth snapshot updates
    4: 15000, // nyc-street0: reconnect every 15s if stalled
    5: 15000, // nyc-lobby0: reconnect every 15s if stalled
    6: 15000  // nyc-beach: reconnect every 15s if stalled
  };

  let currentInputIndex = -1;
  let showingStream = false;
  let switchTimer = null;
  let pollTimer = null;
  let isPollingInFlight = false;

  // Offscreen image element used to preload fresh snapshots without flickering
  const preloaderImg = new Image();
  preloaderImg.crossOrigin = "anonymous";

  function stopPolling() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    isPollingInFlight = false;
    preloaderImg.onload = null;
    preloaderImg.onerror = null;
  }

  /**
   * Periodically preloads a cache-busted frame for the active camera stream
   * and swaps it into `img.src` once downloaded.
   */
  function scheduleNextPoll(camIndex) {
    const interval = STREAM_POLL_INTERVALS[camIndex] || 15000;
    if (!interval || !showingStream || currentInputIndex !== camIndex) return;

    pollTimer = setTimeout(() => {
      if (!showingStream || currentInputIndex !== camIndex || isPollingInFlight) return;

      isPollingInFlight = true;
      const nextUrl = `${WORKER_BASE_URL}?cam=${camIndex}&t=${Date.now()}`;

      preloaderImg.onload = () => {
        isPollingInFlight = false;
        if (showingStream && currentInputIndex === camIndex) {
          img.src = nextUrl;
          scheduleNextPoll(camIndex);
        }
      };

      preloaderImg.onerror = () => {
        isPollingInFlight = false;
        if (showingStream && currentInputIndex === camIndex) {
          scheduleNextPoll(camIndex);
        }
      };

      preloaderImg.src = nextUrl;
    }, interval);
  }

  // Retry loading the active stream after 1.5s if a network error occurs
  img.addEventListener("error", () => {
    if (showingStream && currentInputIndex >= 0 && currentInputIndex < TOTAL_STREAMS) {
      stopPolling();
      setTimeout(() => {
        if (showingStream && currentInputIndex >= 0 && currentInputIndex < TOTAL_STREAMS) {
          img.src = `${WORKER_BASE_URL}?cam=${currentInputIndex}&t=${Date.now()}`;
          scheduleNextPoll(currentInputIndex);
        }
      }, 1500);
    }
  });

  function getRandomIntervalMs(minSec, maxSec) {
    return (minSec + Math.random() * (maxSec - minSec)) * 1000;
  }

  /**
   * Switches between the local video and the 7 remote camera feeds,
   * then schedules the next automatic switch between 40s and 260s later.
   */
  function switchInput(forcedIndex = null) {
    stopPolling();

    let nextIndex = forcedIndex;
    if (nextIndex === null) {
      nextIndex = currentInputIndex;
      while (nextIndex === currentInputIndex) {
        nextIndex = Math.floor(Math.random() * TOTAL_INPUTS);
      }
    }

    currentInputIndex = nextIndex;

    if (currentInputIndex === VIDEO_INDEX) {
      showingStream = false;
      img.removeAttribute("src");
      ensureVideoPlaying();
    } else {
      showingStream = true;
      img.src = `${WORKER_BASE_URL}?cam=${currentInputIndex}&t=${Date.now()}`;
      scheduleNextPoll(currentInputIndex);
    }

    clearTimeout(switchTimer);
    switchTimer = setTimeout(() => switchInput(), getRandomIntervalMs(40, 260));
  }

  // Synchronously unlock AudioContext on first user gesture (pointerdown or keydown)
  const handleUserInteraction = () => {
    soundtrack.start();
    ensureVideoPlaying();
    switchInput();
  };
  document.addEventListener("click", handleUserInteraction, { capture: true });
  document.addEventListener("keydown", handleUserInteraction, { capture: true });

  // Always start on the local video feed
  switchInput(VIDEO_INDEX);

  // ==========================================================================
  // 4. Main Render & Audio Extraction Loop
  // ==========================================================================

  function render() {
    let needsBindGroupUpdate = false;

    // Upload the current frame from either the <video> or <img> to its GPU texture
    if (!showingStream) {
      ensureVideoPlaying();
      if (video.readyState >= video.HAVE_CURRENT_DATA && video.videoWidth > 0) {
        if (video.videoWidth !== videoTexSize.w || video.videoHeight !== videoTexSize.h) {
          videoTex.destroy();
          videoTex = createMediaTexture(video.videoWidth, video.videoHeight);
          videoTexSize = { w: video.videoWidth, h: video.videoHeight };
          needsBindGroupUpdate = true;
        }
        try {
          device.queue.copyExternalImageToTexture(
            { source: video },
            { texture: videoTex },
            [video.videoWidth, video.videoHeight]
          );
        } catch (e) {}
      }
    } else {
      if (img.naturalWidth > 0) {
        if (img.naturalWidth !== streamTexSize.w || img.naturalHeight !== streamTexSize.h) {
          streamTex.destroy();
          streamTex = createMediaTexture(img.naturalWidth, img.naturalHeight);
          streamTexSize = { w: img.naturalWidth, h: img.naturalHeight };
          needsBindGroupUpdate = true;
        }
        try {
          device.queue.copyExternalImageToTexture(
            { source: img },
            { texture: streamTex },
            [img.naturalWidth, img.naturalHeight]
          );
        } catch (e) {}
      }
    }

    if (needsBindGroupUpdate) {
      rebuildBindGroup();
    }

    // Update uniform aspect ratios (accounting for the 5% vertical crop on streams)
    const canvasAspect = canvas.width / canvas.height;
    const videoAspect =
      video.videoWidth && video.videoHeight
        ? video.videoWidth / video.videoHeight
        : canvasAspect;
    const streamAspect =
      img.naturalWidth && img.naturalHeight
        ? img.naturalWidth / (img.naturalHeight * 0.95)
        : videoAspect;

    uniformData[0] = showingStream ? 1.0 : 0.0;
    uniformData[1] = canvasAspect;
    uniformData[2] = videoAspect;
    uniformData[3] = streamAspect;
    device.queue.writeBuffer(uniformBuffer, 0, uniformData);

    // 1. Render the visual frame into the offscreen `sceneTex`
    const commandEncoder = device.createCommandEncoder();
    const currentTexture = context.getCurrentTexture();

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

    // 2. Dispatch compute pass to sample the center column of `sceneTex`
    soundtrack.encodeSample(commandEncoder, sceneTex);

    // 3. Copy the rendered offscreen texture to the visible swap-chain canvas
    commandEncoder.copyTextureToTexture(
      { texture: sceneTex },
      { texture: currentTexture },
      [canvas.width, canvas.height]
    );

    // Submit all render, compute, and copy commands to the GPU queue
    device.queue.submit([commandEncoder.finish()]);

    // Read the sampled brightness column back to the AudioWorklet
    soundtrack.readSamples();

    requestAnimationFrame(render);
  }

  requestAnimationFrame(render);
}

init();
