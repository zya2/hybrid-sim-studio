@group(0) @binding(0) var<storage, read> dye: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> obstacle: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var display: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let i = gid.y * params.width + gid.x;
    var col = dye[i].rgb;
    if (obstacle[i] > 0.5) { col = vec3<f32>(0.35, 0.35, 0.38); }
    textureStore(display, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}
