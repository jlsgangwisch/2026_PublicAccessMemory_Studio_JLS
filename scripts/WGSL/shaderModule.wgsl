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

    // Computes alpha mask where a wider range of blue-dominant pixels become transparent (0.0)
    fn blueKeyAlpha(rgb: vec3<f32>, threshold: f32, softness: f32) -> f32 {
    // Weight green slightly lower so cyan-blues and sky tones also key out
        let maxOther = max(rgb.r, rgb.g * 0.85);
        let blueness = rgb.b - maxOther;
        return 1.0 - smoothstep(threshold, threshold + softness, blueness);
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

        let composited = mix(baseColor, topSample.rgb, topAlpha);
        return vec4<f32>(composited, inBounds);
      }