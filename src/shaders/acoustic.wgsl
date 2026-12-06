// Acoustic FDTD wave shader (v0.3; rectangular rooms v0.4;
// material-based frequency-dependent absorption + multiple
// listeners v0.5; tiled stencil + precomputed boundary data v0.7).
// Same leapfrog wave update as wave.wgsl, but driven by physical
// parameters: `coef_x` / `coef_y` are the per-axis coefficients
// (c*dt/dx)^2 and (c*dt/dy)^2 for the rectangular room's
// anisotropic grid.
//
// Performance (v0.7): the workgroup (16x16 = 256 threads)
// cooperatively loads its 18x18 tile of `curr` (tile + 1-cell
// halo, 324 f32 = 1296 bytes of workgroup memory) and computes
// the stencil from shared memory. Halo loads clamp to the grid
// edge, matching the previous clamped indexing.
//
// Boundary data (v0.7): `boundary` holds one precomputed byte
// per cell, packed 4-per-u32 (see boundary_bytes_2d in
// acoustic.rs): 0 = interior (no loss), 1 = wall, v >= 2 =
// boundary-adjacent free cell whose 2-band filter uses material
// id v - 2 from `materials`. The classification (neighbour wall
// search + outer-boundary material) is done once on the CPU when
// the geometry changes, not per step. The filter itself is the
// same one-pole low/high split as before:
//   s += k * (p - s);  p_low = s;  p_high = p - s;
//   p -= 0.5 * (alpha_low * p_low + alpha_high * p_high)
// with k = 1 - exp(-2*pi*500*dt). This is a 2-band approximation
// of frequency-dependent absorption, NOT a full impedance model
// (see DESIGN.md).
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
    _pad_outer: u32,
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
@group(0) @binding(3) var<storage, read> boundary: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var display: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var<storage, read_write> history: array<f32>;
@group(0) @binding(7) var<storage, read> materials: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> filter_state: array<f32>;

// Tile: workgroup 16x16 plus a 1-cell halo on every side.
var<workgroup> tile: array<f32, 324>; // 18 * 18

fn boundary_byte(i: u32) -> u32 {
    return (boundary[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let w = i32(params.width);
    let h = i32(params.height);
    // Cooperative tile load (clamped halo = edge replication).
    let base = vec2<i32>(wg.xy) * vec2<i32>(16, 16) - vec2<i32>(1, 1);
    let local = lid.x + lid.y * 16u;
    for (var t = local; t < 324u; t += 256u) {
        let ty = i32(t / 18u);
        let tx = i32(t % 18u);
        let gx = clamp(base.x + tx, 0, w - 1);
        let gy = clamp(base.y + ty, 0, h - 1);
        tile[t] = curr[u32(gy) * params.width + u32(gx)];
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let i = gid.y * params.width + gid.x;
    let bbyte = boundary_byte(i);
    let wall = bbyte == 1u;

    var v: f32;
    if (wall) {
        v = 0.0;
    } else {
        // Stencil from the shared tile (local coords + 1 halo).
        let tc = (lid.y + 1u) * 18u + (lid.x + 1u);
        let c = tile[tc];
        let lap_x = tile[tc - 1u] + tile[tc + 1u] - 2.0 * c;
        let lap_y = tile[tc - 18u] + tile[tc + 18u] - 2.0 * c;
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
        // 2-band boundary loss (precomputed classification):
        // interior cells (bbyte == 0) skip the filter entirely.
        if (bbyte >= 2u) {
            let alpha = materials[bbyte - 2u];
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
    if (wall) { col = vec3<f32>(0.35, 0.35, 0.38); }
    textureStore(display, vec2<i32>(x, y), vec4<f32>(col, 1.0));
}
