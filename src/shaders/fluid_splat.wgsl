@group(0) @binding(0) var<storage, read_write> vel: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> dye: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    if (params.splat_active == 0.0) { return; }
    let i = gid.y * params.width + gid.x;
    let dx = f32(gid.x) - params.splat_x;
    let dy = f32(gid.y) - params.splat_y;
    let r2 = max(params.splat_radius * params.splat_radius, 1.0);
    let fall = exp(-(dx * dx + dy * dy) / r2);
    vel[i] += vec2<f32>(params.splat_dx, params.splat_dy) * fall * 220.0;
    dye[i] += vec4<f32>(params.splat_r, params.splat_g, params.splat_b, 1.0) * fall * 0.9;
}
