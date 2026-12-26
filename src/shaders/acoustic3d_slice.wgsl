// Acoustic 3D slice extraction pass (v0.6): copies one
// axis-aligned slice of the current field into the 2D display
// texture without advancing the simulation (used when the user
// changes the slice plane/index while paused). The volume itself
// is never read back to the CPU.
// slice_plane: 0 = XY at z = slice_index, 1 = XZ at y =
// slice_index, 2 = YZ at x = slice_index. Voxel packing matches
// acoustic3d.wgsl (4 bytes per u32, 0 = air).
struct SliceParams {
    n: u32,
    slice_plane: u32,
    slice_index: u32,
    // 0 = opaque (slice display), 1 = alpha follows |p| so quiet
    // areas of the 3D-view pressure planes stay translucent (v0.8).
    alpha_mode: u32,
};

@group(0) @binding(0) var<storage, read> curr: array<f32>;
@group(0) @binding(1) var<storage, read> voxels: array<u32>;
@group(0) @binding(2) var<uniform> params: SliceParams;
@group(0) @binding(3) var display: texture_storage_2d<rgba8unorm, write>;

fn voxel_index(x: u32, y: u32, z: u32) -> u32 {
    return (z * params.n + y) * params.n + x;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.n || gid.y >= params.n) { return; }
    let u = gid.x;
    let v = gid.y;
    let w = params.slice_index;
    var x: u32;
    var y: u32;
    var z: u32;
    if (params.slice_plane == 0u) {
        x = u; y = v; z = w;
    } else if (params.slice_plane == 1u) {
        x = u; y = w; z = v;
    } else {
        x = w; y = u; z = v;
    }
    let i = voxel_index(x, y, z);
    let wall = ((voxels[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu) > 0u;
    let p = curr[i];
    var col = vec3<f32>(p * 1.6, abs(p) * 0.35, -p * 1.6);
    var alpha = 1.0;
    if (params.alpha_mode == 1u) {
        alpha = clamp(0.15 + abs(p) * 1.2, 0.0, 1.0);
    }
    if (wall) {
        col = vec3<f32>(0.35, 0.35, 0.38);
        if (params.alpha_mode == 1u) { alpha = 0.63; }
    }
    textureStore(display, vec2<i32>(i32(u), i32(v)), vec4<f32>(col, alpha));
}
