// Acoustic FDTD wave shader (v0.3; rectangular rooms v0.4;
// material-based frequency-dependent absorption + multiple
// listeners v0.5).
// Same leapfrog wave update as wave.wgsl, but driven by physical
// parameters: `coef_x` / `coef_y` are the per-axis coefficients
// (c*dt/dx)^2 and (c*dt/dy)^2 for the rectangular room's
// anisotropic grid.
//
// Absorption (v0.5): every wall (obstacle) cell carries a material
// id (`material_map`); `materials` holds each material's
// (alpha_low, alpha_high) pair — the 2-band reduction of its
// 6-band octave table (alpha_low = mean of 125/250 Hz,
// alpha_high = mean of 2k/4k Hz). A free cell next to a wall (or
// on the outer boundary, which uses `outer_material`) runs its
// new pressure through a one-pole low/high split with per-cell
// state (`filter_state`):
//   s += k * (p - s);  p_low = s;  p_high = p - s;
//   p -= 0.5 * (alpha_low * p_low + alpha_high * p_high)
// with k = 1 - exp(-2*pi*500*dt). If a cell touches several
// walls, the first one found (left, right, down, up order) wins.
// This is a 2-band approximation of frequency-dependent
// absorption, NOT a full impedance model (see DESIGN.md).
//
// Up to 4 listener cells are recorded every step into
// `history[listener * history_cap + step_index % history_cap]`,
// so the CPU can FFT the impulse responses without per-step
// readback.
struct Params {
    width: u32,
    height: u32,
    coef_x: f32,
    coef_y: f32,
    filter_k: f32,
    inject_x: f32,
    inject_y: f32,
    inject_strength: f32,
    inject_radius: f32,
    osc_value: f32,
    osc_x: f32,
    osc_y: f32,
    osc_radius: f32,
    listener_count: u32,
    outer_material: u32,
    step_index: u32,
    history_cap: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // Listener (x, y) pairs packed two per vec4 (uniform arrays
    // need 16-byte stride): listener i is
    // listeners[i/2][(i%2)*2] / listeners[i/2][(i%2)*2+1].
    listeners: array<vec4<u32>, 2>,
};

@group(0) @binding(0) var<storage, read> curr: array<f32>;
@group(0) @binding(1) var<storage, read> prev: array<f32>;
@group(0) @binding(2) var<storage, read_write> next: array<f32>;
@group(0) @binding(3) var<storage, read> obstacle: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var display: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var<storage, read_write> history: array<f32>;
@group(0) @binding(7) var<storage, read> material_map: array<u32>;
@group(0) @binding(8) var<storage, read> materials: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> filter_state: array<f32>;

fn idx(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(params.width) - 1);
    let cy = clamp(y, 0, i32(params.height) - 1);
    return u32(cy) * params.width + u32(cx);
}

// (alpha_low, alpha_high) for a boundary-adjacent free cell, or
// (-1, -1) when the cell touches no wall and is not on the outer
// boundary. Neighbour order: left, right, down, up.
fn boundary_alpha(x: i32, y: i32) -> vec2<f32> {
    if (obstacle[idx(x - 1, y)] > 0.5) {
        return materials[material_map[idx(x - 1, y)]];
    }
    if (obstacle[idx(x + 1, y)] > 0.5) {
        return materials[material_map[idx(x + 1, y)]];
    }
    if (obstacle[idx(x, y - 1)] > 0.5) {
        return materials[material_map[idx(x, y - 1)]];
    }
    if (obstacle[idx(x, y + 1)] > 0.5) {
        return materials[material_map[idx(x, y + 1)]];
    }
    if (x == 0 || y == 0 || x == i32(params.width) - 1 || y == i32(params.height) - 1) {
        return materials[params.outer_material];
    }
    return vec2<f32>(-1.0, -1.0);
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
        // 2-band boundary loss (v0.5): one-pole low/high split of
        // the new pressure, per-cell filter state.
        let alpha = boundary_alpha(x, y);
        if (alpha.x >= 0.0) {
            var s = filter_state[i];
            s += params.filter_k * (v - s);
            let p_low = s;
            let p_high = v - s;
            v -= 0.5 * (alpha.x * p_low + alpha.y * p_high);
            filter_state[i] = s;
        }
    }
    next[i] = v;

    // Record every listener's pressure for this step (ring buffers).
    if (params.history_cap > 0u) {
        for (var li = 0u; li < params.listener_count; li++) {
            let lv = params.listeners[li >> 1u];
            let lx = lv[(li & 1u) * 2u];
            let ly = lv[(li & 1u) * 2u + 1u];
            if (gid.x == lx && gid.y == ly) {
                history[li * params.history_cap + params.step_index % params.history_cap] = v;
            }
        }
    }

    var col = vec3<f32>(v * 1.6, abs(v) * 0.35, -v * 1.6);
    if (obstacle[i] > 0.5) { col = vec3<f32>(0.35, 0.35, 0.38); }
    textureStore(display, vec2<i32>(x, y), vec4<f32>(col, 1.0));
}
