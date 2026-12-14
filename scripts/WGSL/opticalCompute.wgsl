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


  // Average the RGB values of the three columns, then compute luminance
  let avgColor = (c0 + c1 + c2) / 3.0;
  let luminance = dot(avgColor, vec3<f32>(0.2126, 0.7152, 0.0722));
  audioOut[y] = (luminance * 2.0) - 1.0;
}
