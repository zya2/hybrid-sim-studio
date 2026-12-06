// Vorticity step 2: confinement force.
// N = normalize(grad |curl|); force = strength * (N x curl) * dt,
// with curl treated as the vector (0, 0, omega):
// N x curl = (N.y * omega, -N.x * omega). Added to the velocity.
@group(0) @binding(0) var<storage, read> curl: array<f32>;
@group(0) @binding(1) var<storage, read_write> vel: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> obstacle: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    if (params.vorticity_strength == 0.0) { return; }
    let w = params.width; let h = params.height;
    let x = i32(gid.x); let y = i32(gid.y);
    let i = gid.y * w + gid.x;
    if (obstacle[i] > 0.5) { return; }
    let gx = 0.5 * (abs(curl[cell_index(x + 1, y, w, h)]) - abs(curl[cell_index(x - 1, y, w, h)]));
    let gy = 0.5 * (abs(curl[cell_index(x, y + 1, w, h)]) - abs(curl[cell_index(x, y - 1, w, h)]));
    let len = max(length(vec2<f32>(gx, gy)), 1e-5);
    let n = vec2<f32>(gx, gy) / len;
    let omega = curl[i];
    let force = params.vorticity_strength * vec2<f32>(n.y * omega, -n.x * omega) * params.dt;
    vel[i] += force;
}
