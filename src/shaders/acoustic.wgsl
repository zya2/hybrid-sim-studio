// Acoustic FDTD wave shader (v0.3, rectangular rooms v0.4).
// Same leapfrog wave update as wave.wgsl, but driven by physical
// parameters: `coef_x` / `coef_y` are the per-axis coefficients
// (c*dt/dx)^2 and (c*dt/dy)^2 for the rectangular room's anisotropic
// grid, and cells adjacent to a wall (obstacle) or to the outer
// boundary lose energy every step by the factor
// (1 - ABSORPTION_COEF * absorption). This is a simple energy-loss
// boundary model, NOT a full impedance model (see DESIGN.md). The
// listener cell value is recorded into the history ring buffer at
// `step_index % history_cap` every step, so the CPU can FFT the
// impulse response without per-step readback.
struct Params {
    width: u32,
    height: u32,
    coef_x: f32,
    coef_y: f32,
    absorption: f32,
    inject_x: f32,
    inject_y: f32,
    inject_strength: f32,
    inject_radius: f32,
    osc_value: f32,
    osc_x: f32,
    osc_y: f32,
    osc_radius: f32,
    listener_x: u32,
    listener_y: u32,
    step_index: u32,
    history_cap: u32,
};

@group(0) @binding(0) var<storage, read> curr: array<f32>;
@group(0) @binding(1) var<storage, read> prev: array<f32>;
@group(0) @binding(2) var<storage, read_write> next: array<f32>;
@group(0) @binding(3) var<storage, read> obstacle: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var display: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var<storage, read_write> history: array<f32>;

fn idx(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(params.width) - 1);
    let cy = clamp(y, 0, i32(params.height) - 1);
    return u32(cy) * params.width + u32(cx);
}

fn is_boundary_cell(x: i32, y: i32) -> bool {
    if (x == 0 || y == 0 || x == i32(params.width) - 1 || y == i32(params.height) - 1) {
        return true;
    }
    return obstacle[idx(x - 1, y)] > 0.5
        || obstacle[idx(x + 1, y)] > 0.5
        || obstacle[idx(x, y - 1)] > 0.5
        || obstacle[idx(x, y + 1)] > 0.5;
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
        let lap_x = curr[idx(x - 1, y)] + curr[idx(x + 1, y)] - 2.0 * c;
        let lap_y = curr[idx(x, y - 1)] + curr[idx(x, y + 1)] - 2.0 * c;
        v = 2.0 * c - prev[i] + params.coef_x * lap_x + params.coef_y * lap_y;

        if (params.inject_strength != 0.0) {
            let dx = f32(gid.x) - params.inject_x;
            let dy = f32(gid.y) - params.inject_y;
            let r2 = max(params.inject_radius * params.inject_radius, 1.0);
            v += params.inject_strength * exp(-(dx * dx + dy * dy) / r2);
        }
        if (params.osc_value != 0.0) {
            let dx = f32(gid.x) - params.osc_x;
            let dy = f32(gid.y) - params.osc_y;
            let r2 = max(params.osc_radius * params.osc_radius, 1.0);
            v += params.osc_value * exp(-(dx * dx + dy * dy) / r2);
        }
        // Simple absorption: boundary-adjacent cells lose a fraction
        // of amplitude every step, proportional to the coefficient.
        if (params.absorption > 0.0 && is_boundary_cell(x, y)) {
            v *= 1.0 - 0.5 * params.absorption;
        }
    }
    next[i] = v;

    // Record the listener pressure for this step (ring buffer).
    if (gid.x == params.listener_x && gid.y == params.listener_y && params.history_cap > 0u) {
        history[params.step_index % params.history_cap] = v;
    }

    var col = vec3<f32>(v * 1.6, abs(v) * 0.35, -v * 1.6);
    if (obstacle[i] > 0.5) { col = vec3<f32>(0.35, 0.35, 0.38); }
    textureStore(display, vec2<i32>(x, y), vec4<f32>(col, 1.0));
}
