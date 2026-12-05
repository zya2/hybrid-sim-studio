@group(0) @binding(0) var<storage, read> vel: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> divergence: array<f32>;
@group(0) @binding(2) var<storage, read> obstacle: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let w = params.width; let h = params.height;
    let x = i32(gid.x); let y = i32(gid.y);
    let i = gid.y * w + gid.x;
    if (obstacle[i] > 0.5) { divergence[i] = 0.0; return; }
    let l = vel[cell_index(x - 1, y, w, h)].x;
    let r = vel[cell_index(x + 1, y, w, h)].x;
    let b = vel[cell_index(x, y - 1, w, h)].y;
    let t = vel[cell_index(x, y + 1, w, h)].y;
    divergence[i] = -0.5 * ((r - l) + (t - b));
}
