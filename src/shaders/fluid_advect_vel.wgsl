@group(0) @binding(0) var<storage, read> vel_in: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> vel_out: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> params: Params;

fn sample_vel(px: f32, py: f32) -> vec2<f32> {
    let w = params.width; let h = params.height;
    let x0 = i32(floor(px)); let y0 = i32(floor(py));
    let fx = px - f32(x0); let fy = py - f32(y0);
    let a = vel_in[cell_index(x0, y0, w, h)];
    let b = vel_in[cell_index(x0 + 1, y0, w, h)];
    let c = vel_in[cell_index(x0, y0 + 1, w, h)];
    let d = vel_in[cell_index(x0 + 1, y0 + 1, w, h)];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let i = gid.y * params.width + gid.x;
    let v = vel_in[i];
    let back_x = f32(gid.x) - params.dt * v.x;
    let back_y = f32(gid.y) - params.dt * v.y;
    vel_out[i] = sample_vel(back_x, back_y) * params.vel_dissipation;
}
