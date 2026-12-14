struct TrainParams {
  learningRate: f32,
  pad1: f32,
  pad2: f32,
  pad3: f32,
};

@group(0) @binding(0) var<storage, read_write> weights: array<f32>;
@group(0) @binding(1) var prev1Tex: texture_2d<f32>;
@group(0) @binding(2) var prev2Tex: texture_2d<f32>;
@group(0) @binding(3) var prev3Tex: texture_2d<f32>;
@group(0) @binding(4) var lastPredTex: texture_2d<f32>;
@group(0) @binding(5) var<uniform> params: TrainParams;

fn loadClamped(tex: texture_2d<f32>, coord: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
  let c = clamp(coord, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(tex, vec2<u32>(c), 0).rgb;
}

@compute @workgroup_size(1)
fn main() {
  let dims = vec2<i32>(textureDimensions(prev1Tex));
  var gradAccum: array<f32, 267>;
  for (var i = 0u; i < 267u; i = i + 1u) {
    gradAccum[i] = 0.0;
  }

  let gridX = 16;
  let gridY = 9;
  var sampleCount = 0.0;

  for (var gy = 0; gy < gridY; gy = gy + 1) {
    let sy = ((gy * 2 + 1) * dims.y) / (gridY * 2);
    for (var gx = 0; gx < gridX; gx = gx + 1) {
      let sx = ((gx * 2 + 1) * dims.x) / (gridX * 2);
      let pos = vec2<i32>(sx, sy);

      // Ignore pixels outside the 640x360 stream bounds
      let centerSample = textureLoad(prev1Tex, vec2<u32>(pos), 0);
      if (centerSample.a < 0.5) {
        continue;
      }

      let currCenter = centerSample.rgb;
      let lastPred = loadClamped(lastPredTex, pos, dims);

      // Forward pass on (prev2, prev3) -> reproduces lastPred
      var x: array<f32, 18>;
      var idx = 0u;
      for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
          let samplePos = pos + vec2<i32>(dx, dy);
          let c1 = loadClamped(prev2Tex, samplePos, dims);
          let c2 = loadClamped(prev3Tex, samplePos, dims);
          let delta = c1 - c2;

          let lumaDiff = dot(delta, vec3<f32>(0.299, 0.587, 0.114));
          let lumaCurr = dot(c1, vec3<f32>(0.299, 0.587, 0.114));
          x[idx] = lumaDiff * 3.5;
          x[idx + 9u] = (lumaCurr - 0.5) * 1.5;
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

      // Error between what was predicted last frame and actual current color
      let err = lastPred - currCenter;
      let dOut = array<f32, 3>(err.r, err.g, err.b);

      var dHidden: array<f32, 12>;
      for (var j = 0u; j < 12u; j = j + 1u) {
        var dh = 0.0;
        for (var k = 0u; k < 3u; k = k + 1u) {
          let wIdx = 228u + j * 3u + k;
          gradAccum[wIdx] += h[j] * dOut[k];
          dh += weights[wIdx] * dOut[k];
        }
        dHidden[j] = dh * (1.0 - h[j] * h[j]);
      }

      for (var k = 0u; k < 3u; k = k + 1u) {
        gradAccum[264u + k] += dOut[k];
      }

      for (var j = 0u; j < 12u; j = j + 1u) {
        gradAccum[216u + j] += dHidden[j];
        for (var i = 0u; i < 18u; i = i + 1u) {
          gradAccum[i * 12u + j] += x[i] * dHidden[j];
        }
      }

      sampleCount += 1.0;
    }
  }

  let lr = params.learningRate;
  if (sampleCount > 0.0) {
    let invSamples = 1.0 / sampleCount;
    for (var idx = 0u; idx < 267u; idx = idx + 1u) {
      let grad = clamp(gradAccum[idx] * invSamples, -0.5, 0.5);
      // Gentle decay (0.996) keeps weights from drifting into white/black saturation
      weights[idx] = weights[idx] * 0.996 - lr * grad;
    }
  }
}