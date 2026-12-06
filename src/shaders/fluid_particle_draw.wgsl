// Tracer particle rendering (v0.5): scatter each particle as one
// bright texel into the display texture, after the dye display
// pass has written the smoke. Colour: white, or a blue->red
// speed ramp when particle_color_mode == 1 (t = clamp(speed/60),
// same formula as cpu::particle_color). If several particles hit
// one texel the last write wins.
@group(0) @binding(0) var<storage, read> particles: array<vec4<f32>>;
@group(0) @binding(1) var display: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.particle_count) { return; }
    let p = particles[i];
    let x = i32(floor(p.x));
    let y = i32(floor(p.y));
    if (x < 0 || y < 0 || x >= i32(params.width) || y >= i32(params.height)) { return; }
    var col = vec3<f32>(1.0, 1.0, 1.0);
    if (params.particle_color_mode == 1u) {
        let t = clamp(p.w / 60.0, 0.0, 1.0);
        col = vec3<f32>(0.2 + 0.8 * t, 0.4 + 0.3 * (1.0 - t), 1.0 - 0.9 * t);
    }
    textureStore(display, vec2<i32>(x, y), vec4<f32>(col, 1.0));
}
