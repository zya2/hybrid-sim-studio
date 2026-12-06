@group(0) @binding(0) var<storage, read_write> vel: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> dye: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;

// Manual mouse splat + continuous emitters (v0.7). Both use the
// same Gaussian kernel exp(-d^2/r^2). Emitter gains mirror
// EMITTER_VEL_GAIN / EMITTER_DYE_GAIN in fluid.rs and the CPU
// solver in cpu.rs: per step a cell receives
//   vel += dir * speed * fall * (dt * 60) * 0.05
//   dye += vec4(color, 1) * dye_amount * fall * (dt * 60) * 0.9
// Pulsed emitters are flags while fract(sim_time / period) < duty.
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let i = gid.y * params.width + gid.x;
    let px = f32(gid.x);
    let py = f32(gid.y);

    if (params.splat_active != 0.0) {
        let dx = px - params.splat_x;
        let dy = py - params.splat_y;
        let r2 = max(params.splat_radius * params.splat_radius, 1.0);
        let fall = exp(-(dx * dx + dy * dy) / r2);
        vel[i] += vec2<f32>(params.splat_dx, params.splat_dy) * fall * 220.0;
        dye[i] += vec4<f32>(params.splat_r, params.splat_g, params.splat_b, 1.0) * fall * 0.9;
    }

    let gain = params.dt * 60.0;
    for (var e = 0u; e < 4u; e++) {
        let em = params.emitters[e];
        if (em.flags.x == 0.0) { continue; }
        if (em.flags.y != 0.0) {
            // Pulse mode: flags during the duty fraction.
            let period = em.misc.z;
            if (period > 0.0 && fract(params.emitter_sim_time / period) >= em.misc.w) {
                continue;
            }
        }
        let dx = px - em.pos_dir.x;
        let dy = py - em.pos_dir.y;
        let r2 = max(em.misc.x * em.misc.x, 1.0);
        let fall = exp(-(dx * dx + dy * dy) / r2);
        if (fall < 0.001) { continue; }
        vel[i] += em.pos_dir.zw * em.misc.y * fall * gain * 0.05;
        dye[i] += vec4<f32>(em.color.xyz, 1.0) * em.color.w * fall * gain * 0.9;
    }
}
