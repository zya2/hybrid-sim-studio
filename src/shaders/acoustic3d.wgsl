// Acoustic 3D FDTD wave shader (v0.6).
// 7-point leapfrog stencil on an n x n x n voxel grid:
//   v = 2*c - prev + coef_x*lap_x + coef_y*lap_y + coef_z*lap_z
// with per-axis coefficients (c*dt/d_axis)^2 from the 3D CFL
// condition (see acoustic_grid_params_3d in acoustic.rs).
//
// Voxels: one byte per voxel, packed 4-per-u32 (little-endian).
// 0 = air, v > 0 = wall with material id (v - 1). `materials`
// holds each material's (alpha_low, alpha_high) pair — the same
// 2-band reduction of the 6-band octave table as the 2D shader.
//
// Absorption: a free voxel next to a wall, or on an outer room
// face, runs its new pressure through the one-pole low/high
// split with per-voxel state (`filter_state`):
//   s += k * (p - s);  p_low = s;  p_high = p - s;
//   p -= 0.5 * (alpha_low * p_low + alpha_high * p_high)
// Neighbour search order: -x, +x, -y, +y, -z, +z (first wall
// found wins). Outer faces are checked afterwards in the order
// x-, x+, y-, y+, z- (floor), z+ (ceiling), using
// `face_materials`. This is the same 2-band approximation as 2D,
// NOT a full impedance model (see DESIGN.md).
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
    // Face material ids [x-, x+, y-, y+, z-, z+, pad, pad].
    face_materials: array<vec4<u32>, 2>,
    // Listener (x, y, z, pad) vec4s.
    listeners: array<vec4<u32>, 4>,
};

@group(0) @binding(0) var<storage, read> curr: array<f32>;
@group(0) @binding(1) var<storage, read> prev: array<f32>;
@group(0) @binding(2) var<storage, read_write> next: array<f32>;
@group(0) @binding(3) var<storage, read> voxels: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var display: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var<storage, read_write> history: array<f32>;
@group(0) @binding(7) var<storage, read> materials: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> filter_state: array<f32>;

fn idx(x: i32, y: i32, z: i32) -> u32 {
    let m = i32(params.n) - 1;
    let cx = clamp(x, 0, m);
    let cy = clamp(y, 0, m);
    let cz = clamp(z, 0, m);
    return (u32(cz) * params.n + u32(cy)) * params.n + u32(cx);
}

// Voxel byte at (x, y, z): 0 = air, v > 0 = wall, material v - 1.
fn voxel_at(x: i32, y: i32, z: i32) -> u32 {
    let i = idx(x, y, z);
    return (voxels[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

fn face_material(face: u32) -> vec2<f32> {
    let fv = params.face_materials[face >> 2u];
    return materials[fv[face & 3u]];
}

// (alpha_low, alpha_high) for a boundary-adjacent free voxel, or
// (-1, -1) when it touches no wall and is not on an outer face.
// Neighbour order: -x, +x, -y, +y, -z, +z; faces x-, x+, y-, y+,
// z-, z+.
fn boundary_alpha(x: i32, y: i32, z: i32) -> vec2<f32> {
    var v = voxel_at(x - 1, y, z);
    if (v > 0u) { return materials[v - 1u]; }
    v = voxel_at(x + 1, y, z);
    if (v > 0u) { return materials[v - 1u]; }
    v = voxel_at(x, y - 1, z);
    if (v > 0u) { return materials[v - 1u]; }
    v = voxel_at(x, y + 1, z);
    if (v > 0u) { return materials[v - 1u]; }
    v = voxel_at(x, y, z - 1);
    if (v > 0u) { return materials[v - 1u]; }
    v = voxel_at(x, y, z + 1);
    if (v > 0u) { return materials[v - 1u]; }
    let m = i32(params.n) - 1;
    if (x == 0) { return face_material(0u); }
    if (x == m) { return face_material(1u); }
    if (y == 0) { return face_material(2u); }
    if (y == m) { return face_material(3u); }
    if (z == 0) { return face_material(4u); }
    if (z == m) { return face_material(5u); }
    return vec2<f32>(-1.0, -1.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.n || gid.y >= params.n || gid.z >= params.n) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let z = i32(gid.z);
    let i = idx(x, y, z);
    let wall = voxel_at(x, y, z) > 0u;

    var v: f32;
    if (wall) {
        v = 0.0;
    } else {
        let c = curr[i];
        let lap_x = curr[idx(x - 1, y, z)] + curr[idx(x + 1, y, z)] - 2.0 * c;
        let lap_y = curr[idx(x, y - 1, z)] + curr[idx(x, y + 1, z)] - 2.0 * c;
        let lap_z = curr[idx(x, y, z - 1)] + curr[idx(x, y, z + 1)] - 2.0 * c;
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
        // 2-band boundary loss: one-pole low/high split of the new
        // pressure, per-voxel filter state (same as 2D).
        let alpha = boundary_alpha(x, y, z);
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
