// Tracer particle advection (v0.5): RK2 (midpoint) integration
// through the velocity field with bilinear sampling, mirroring
// CpuFluidSim::advect_particles. Particle layout: vec4(x, y, age,
// speed). Particles older than the lifetime, outside the domain,
// or inside an obstacle respawn at a hash-random position
// (seed = particle index, frame = step counter; same integer
// hash as the CPU version).
@group(0) @binding(0) var<storage, read> vel: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> particles: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> obstacle: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn sample_vel(px: f32, py: f32) -> vec2<f32> {
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let a = vel[cell_index(x0, y0, params.width, params.height)];
    let b = vel[cell_index(x0 + 1, y0, params.width, params.height)];
    let c = vel[cell_index(x0, y0 + 1, params.width, params.height)];
    let d = vel[cell_index(x0 + 1, y0 + 1, params.width, params.height)];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

fn hash01(seed: u32, frame: u32, salt: u32) -> f32 {
    var h = seed * 0x9E3779B1u + frame * 0x85EBCA6Bu + salt * 0x27D4EB2Fu;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    return f32(h >> 8u) / 16777216.0;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.particle_count) { return; }
    var p = particles[i];
    let pos = p.xy;
    let k1 = sample_vel(pos.x, pos.y);
    let mid = pos + 0.5 * params.dt * k1;
    let k2 = sample_vel(mid.x, mid.y);
    var npos = pos + params.dt * k2;
    var age = p.z + params.dt;
    var speed = length(k2);

    let wf = f32(params.width);
    let hf = f32(params.height);
    let out = npos.x < 0.0 || npos.x >= wf || npos.y < 0.0 || npos.y >= hf;
    var in_wall = false;
    if (!out) {
        in_wall = obstacle[cell_index(i32(npos.x), i32(npos.y), params.width, params.height)] > 0.5;
    }
    if (age > params.particle_lifetime || out || in_wall) {
        var placed = false;
        for (var salt = 0u; salt < 4u; salt++) {
            let nx = hash01(i, params.particle_frame, salt * 2u) * wf;
            let ny = hash01(i, params.particle_frame, salt * 2u + 1u) * hf;
            if (obstacle[cell_index(i32(nx), i32(ny), params.width, params.height)] <= 0.5) {
                npos = vec2<f32>(nx, ny);
                placed = true;
                break;
            }
        }
        if (!placed) {
            npos = vec2<f32>(
                hash01(i, params.particle_frame, 0u) * wf,
                hash01(i, params.particle_frame, 1u) * hf,
            );
        }
        age = 0.0;
        speed = 0.0;
    }
    particles[i] = vec4<f32>(npos, age, speed);
}
