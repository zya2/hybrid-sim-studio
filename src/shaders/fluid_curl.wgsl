// Vorticity step 1: curl (z-component of vorticity) of the velocity field.
// omega = dv/dx - du/dy, central differences.
@group(0) @binding(0) var<storage, read> vel: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> curl: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let w = params.width; let h = params.height;
    let x = i32(gid.x); let y = i32(gid.y);
    let i = gid.y * w + gid.x;
    let r = vel[cell_index(x + 1, y, w, h)];
    let l = vel[cell_index(x - 1, y, w, h)];
    let t = vel[cell_index(x, y + 1, w, h)];
    let b = vel[cell_index(x, y - 1, w, h)];
    curl[i] = 0.5 * ((r.y - l.y) - (t.x - b.x));
}
