@group(0) @binding(0) var<storage, read> pressure: array<f32>;
@group(0) @binding(1) var<storage, read_write> vel: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> obstacle: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let w = params.width; let h = params.height;
    let x = i32(gid.x); let y = i32(gid.y);
    let i = gid.y * w + gid.x;
    if (obstacle[i] > 0.5) { vel[i] = vec2<f32>(0.0, 0.0); return; }
    let l = pressure[cell_index(x - 1, y, w, h)];
    let r = pressure[cell_index(x + 1, y, w, h)];
    let b = pressure[cell_index(x, y - 1, w, h)];
    let t = pressure[cell_index(x, y + 1, w, h)];
    var v = vel[i];
    v.x -= 0.5 * (r - l);
    v.y -= 0.5 * (t - b);
    vel[i] = v;
}
