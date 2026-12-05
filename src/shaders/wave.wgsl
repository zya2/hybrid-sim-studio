struct Params {
    width: u32,
    height: u32,
    damping: f32,
    speed: f32,          // Courant number c (0 < c <= 0.5 recommended)
    inject_x: f32,
    inject_y: f32,
    inject_strength: f32,
    inject_radius: f32,
    osc_value: f32,      // 0.0 when oscillator is off
    osc_x: f32,
    osc_y: f32,
    osc_radius: f32,
};

@group(0) @binding(0) var<storage, read> curr: array<f32>;
@group(0) @binding(1) var<storage, read> prev: array<f32>;
@group(0) @binding(2) var<storage, read_write> next: array<f32>;
@group(0) @binding(3) var<storage, read> obstacle: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var display: texture_storage_2d<rgba8unorm, write>;

fn idx(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(params.width) - 1);
    let cy = clamp(y, 0, i32(params.height) - 1);
    return u32(cy) * params.width + u32(cx);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let i = idx(x, y);

    var v: f32;
    if (obstacle[i] > 0.5) {
        v = 0.0;
    } else {
        let c = curr[i];
        let lap = curr[idx(x - 1, y)] + curr[idx(x + 1, y)] + curr[idx(x, y - 1)] + curr[idx(x, y + 1)] - 4.0 * c;
        v = (2.0 * c - prev[i] + params.speed * params.speed * lap) * params.damping;

        // Mouse pulse injection (gaussian).
        if (params.inject_strength != 0.0) {
            let dx = f32(gid.x) - params.inject_x;
            let dy = f32(gid.y) - params.inject_y;
            let r2 = max(params.inject_radius * params.inject_radius, 1.0);
            v += params.inject_strength * exp(-(dx * dx + dy * dy) / r2);
        }
        // Continuous oscillator source (acoustics preview).
        if (params.osc_value != 0.0) {
            let dx = f32(gid.x) - params.osc_x;
            let dy = f32(gid.y) - params.osc_y;
            let r2 = max(params.osc_radius * params.osc_radius, 1.0);
            v += params.osc_value * exp(-(dx * dx + dy * dy) / r2);
        }
    }
    next[i] = v;

    // Display: positive = warm, negative = cool, obstacles = grey.
    var col = vec3<f32>(v * 1.6, abs(v) * 0.35, -v * 1.6);
    if (obstacle[i] > 0.5) { col = vec3<f32>(0.35, 0.35, 0.38); }
    textureStore(display, vec2<i32>(x, y), vec4<f32>(col, 1.0));
}
