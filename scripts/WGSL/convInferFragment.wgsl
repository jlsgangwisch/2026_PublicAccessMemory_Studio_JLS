@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var prev1Tex: texture_2d<f32>;
@group(0) @binding(2) var prev2Tex: texture_2d<f32>;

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

  // Skip pixels outside the 640x360 stream bounds so the border stays completely dark
  let centerSample = textureLoad(prev1Tex, vec2<u32>(pos), 0);
  if (centerSample.a < 0.5) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  let currCenter = centerSample.rgb;
  let prevCenter = textureLoad(prev2Tex, vec2<u32>(pos), 0).rgb;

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

  var outDelta: array<f32, 3>;
  for (var k = 0u; k < 3u; k = k + 1u) {
    var sum = weights[264u + k];
    for (var j = 0u; j < 12u; j = j + 1u) {
      sum += h[j] * weights[228u + j * 3u + k];
    }
    // Gentle clamp prevents harsh black/white strobing
    outDelta[k] = clamp(sum * 0.65, -0.35, 0.35);
  }

  let rawPredicted = clamp(
    currCenter + vec3<f32>(outDelta[0], outDelta[1], outDelta[2]),
    vec3<f32>(0.0),
    vec3<f32>(1.0)
  );

  // Soft temporal persistence: melts frame changes into slow hypnagogic afterimages
  let hypnagogicColor = mix(prevCenter, rawPredicted, 0.22);

  return vec4<f32>(hypnagogicColor, 1.0);
}