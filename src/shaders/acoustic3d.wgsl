// Acoustic 3D FDTD wave shader (v0.6; tiled + precomputed
// boundary data in v0.7).
// 7-point leapfrog stencil on an n x n x n voxel grid:
//   v = 2*c - prev + coef_x*lap_x + coef_y*lap_y + coef_z*lap_z
// with per-axis coefficients (c*dt/d_axis)^2 from the 3D CFL
// condition (see acoustic_grid_params_3d in acoustic.rs).
//
// Performance (v0.7): the workgroup (8x8x4 = 256 threads)
// cooperatively loads its 10x10x6 tile of `curr` (tile + 1-cell
// halo, 600 f32 = 2400 bytes of workgroup memory) and computes
// the stencil from shared memory, so each global `curr` value is
// read from DRAM about once instead of 7 times. Halo loads clamp
// to the volume edge, exactly matching the previous clamped
// indexing. `prev`/`next` are single reads/writes and stay global.
//
// Boundary data (v0.7): `boundary` holds one precomputed byte
// per voxel, packed 4-per-u32 (see boundary_bytes_3d in
// acoustic.rs): 0 = interior (no loss), 1 = wall, v >= 2 =
// boundary-adjacent free voxel whose 2-band filter uses material
// id v - 2 from `materials`. The classification (neighbour wall
// search + room-face materials) is done once on the CPU when the
// geometry changes, not per step. The filter itself is unchanged:
//   s += k * (p - s);  p_low = s;  p_high = p - s;
//   p -= 0.5 * (alpha_low * p_low + alpha_high * p_high)
//
// Display: only voxels on the selected slice plane are written
// to the 2D display texture (slice_plane: 0 = XY at z =
// slice_index, 1 = XZ at y = slice_index, 2 = YZ at x =
// slice_index), so the whole volume is never read back.
//
// Up to 4 listener voxels are recorded every step into
// `history[listener * history_cap + step_index % history_cap]`.
struct Params {
    n: u32,
    coef_x: f32,
    coef_y: f32,
    coef_z: f32,
    filter_k: f32,
    inject_x: f32,
    inject_y: f32,
    inject_z: f32,
    inject_strength: f32,
    inject_radius: f32,
    osc_value: f32,
    osc_x: f32,
    osc_y: f32,
    osc_z: f32,
    osc_radius: f32,
    listener_count: u32,
    step_index: u32,
    history_cap: u32,
    slice_plane: u32,
    slice_index: u32,
    // Unused since v0.7 (face materials are baked into the
    // boundary bytes); kept for uniform layout stability.
    _pad_faces: array<vec4<u32>, 2>,
    // Listener (x, y, z, pad) vec4s.
    listeners: array<vec4<u32>, 4>,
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

// Tile: workgroup 8x8x4 plus a 1-cell halo on every side.
var<workgroup> tile: array<f32, 600>; // 10 * 10 * 6

fn boundary_byte(i: u32) -> u32 {
    return (boundary[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(8, 8, 4)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let n = i32(params.n);
    let m = n - 1;
    // Cooperative tile load: halo origin is one cell before the
    // workgroup's first voxel. Loads clamp to the volume edge
    // (edge replication, as the previous clamped indexing did).
    let base = vec3<i32>(wg) * vec3<i32>(8, 8, 4) - vec3<i32>(1, 1, 1);
    let local = lid.x + lid.y * 8u + lid.z * 64u;
    for (var t = local; t < 600u; t += 256u) {
        let tz = i32(t / 100u);
        let ty = i32((t % 100u) / 10u);
        let tx = i32(t % 10u);
        let gx = clamp(base.x + tx, 0, m);
        let gy = clamp(base.y + ty, 0, m);
        let gz = clamp(base.z + tz, 0, m);
        tile[t] = curr[(u32(gz) * params.n + u32(gy)) * params.n + u32(gx)];
    }
    workgroupBarrier();

    if (gid.x >= params.n || gid.y >= params.n || gid.z >= params.n) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let z = i32(gid.z);
    let i = (gid.z * params.n + gid.y) * params.n + gid.x;
    let bbyte = boundary_byte(i);
    let wall = bbyte == 1u;

    var v: f32;
    if (wall) {
        v = 0.0;
    } else {
        // Stencil from the shared tile (local coords + 1 halo).
        let lx = lid.x + 1u;
        let ly = lid.y + 1u;
        let lz = lid.z + 1u;
        let tc = lz * 100u + ly * 10u + lx;
        let c = tile[tc];
        let lap_x = tile[tc - 1u] + tile[tc + 1u] - 2.0 * c;
        let lap_y = tile[tc - 10u] + tile[tc + 10u] - 2.0 * c;
        let lap_z = tile[tc - 100u] + tile[tc + 100u] - 2.0 * c;
        v = 2.0 * c - prev[i]
            + params.coef_x * lap_x
            + params.coef_y * lap_y
            + params.coef_z * lap_z;

        if (params.inject_strength != 0.0) {
            let dx = f32(gid.x) - params.inject_x;
            let dy = f32(gid.y) - params.inject_y;
            let dz = f32(gid.z) - params.inject_z;
            let r2 = max(params.inject_radius * params.inject_radius, 1.0);
            v += params.inject_strength * exp(-(dx * dx + dy * dy + dz * dz) / r2);
        }
        if (params.osc_value != 0.0) {
            let dx = f32(gid.x) - params.osc_x;
            let dy = f32(gid.y) - params.osc_y;
            let dz = f32(gid.z) - params.osc_z;
            let r2 = max(params.osc_radius * params.osc_radius, 1.0);
            v += params.osc_value * exp(-(dx * dx + dy * dy + dz * dz) / r2);
        }
        // 2-band boundary loss (precomputed classification):
        // interior voxels (bbyte == 0) skip the filter entirely.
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
            let l = params.listeners[li];
            if (gid.x == l.x && gid.y == l.y && gid.z == l.z) {
                history[li * params.history_cap + params.step_index % params.history_cap] = v;
            }
        }
    }

    // Write this voxel to the display texture only when it lies on
    // the selected slice plane.
    var on_slice = false;
    var uv = vec2<i32>(0, 0);
    if (params.slice_plane == 0u) {
        on_slice = gid.z == params.slice_index;
        uv = vec2<i32>(x, y);
    } else if (params.slice_plane == 1u) {
        on_slice = gid.y == params.slice_index;
        uv = vec2<i32>(x, z);
    } else {
        on_slice = gid.x == params.slice_index;
        uv = vec2<i32>(y, z);
    }
    if (on_slice) {
        var col = vec3<f32>(v * 1.6, abs(v) * 0.35, -v * 1.6);
        if (wall) { col = vec3<f32>(0.35, 0.35, 0.38); }
        textureStore(display, uv, vec4<f32>(col, 1.0));
    }
}
