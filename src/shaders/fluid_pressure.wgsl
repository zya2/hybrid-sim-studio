@group(0) @binding(0) var<storage, read> pressure_in: array<f32>;
@group(0) @binding(1) var<storage, read> divergence: array<f32>;
@group(0) @binding(2) var<storage, read_write> pressure_out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let w = params.width; let h = params.height;
    let x = i32(gid.x); let y = i32(gid.y);
    let i = gid.y * w + gid.x;
    let l = pressure_in[cell_index(x - 1, y, w, h)];
    let r = pressure_in[cell_index(x + 1, y, w, h)];
    let b = pressure_in[cell_index(x, y - 1, w, h)];
    let t = pressure_in[cell_index(x, y + 1, w, h)];
    pressure_out[i] = (l + r + b + t + divergence[i]) * 0.25;
}
