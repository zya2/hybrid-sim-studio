//! CPU solvers (Rayon-parallel) replicating the GPU WGSL semantics.
//!
//! These are the fallback / hybrid partners of `wave.rs` and `fluid.rs`:
//! same equations, same parameter structs, same colour mapping. Used when
//! the user selects CPU mode, or automatically (Auto) when no real GPU
//! adapter is available and wgpu fell back to a software adapter.
//!
//! Deliberate divergences from the GPU version are listed in DESIGN.md;
//! in short: arithmetic is identical f32 math, but cell loops run over
//! Rayon row-parallel iterators instead of GPU workgroups, so floating
//! point summation order inside a cell is the same (per-cell formulas are
//! unchanged) and results should match the GPU version closely.

use rayon::prelude::*;

use crate::acoustic::AcousticParams;
use crate::fluid::FluidParams;
use crate::wave::WaveParams;

fn clamp_idx(x: i32, y: i32, w: u32, h: u32) -> usize {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    cy * w as usize + cx
}

fn to_byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0) as u8
}

// ---------------------------------------------------------------- Wave

pub struct CpuWaveSim {
    pub width: u32,
    pub height: u32,
    curr: Vec<f32>,
    prev: Vec<f32>,
    next: Vec<f32>,
    obstacle: Vec<f32>,
}

impl CpuWaveSim {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width * height) as usize;
        Self {
            width,
            height,
            curr: vec![0.0; n],
            prev: vec![0.0; n],
            next: vec![0.0; n],
            obstacle: vec![0.0; n],
        }
    }

    pub fn set_obstacles(&mut self, data: &[f32]) {
        self.obstacle.copy_from_slice(data);
    }

    pub fn clear(&mut self) {
        for buf in [&mut self.curr, &mut self.prev, &mut self.next] {
            buf.par_iter_mut().for_each(|v| *v = 0.0);
        }
    }

    pub fn probe(&self, x: u32, y: u32) -> f32 {
        let x = x.min(self.width - 1);
        let y = y.min(self.height - 1);
        self.curr[(y * self.width + x) as usize]
    }

    /// One step, mirroring src/shaders/wave.wgsl.
    pub fn step(&mut self, params: &WaveParams) {
        let (w, h) = (self.width, self.height);
        let curr = &self.curr;
        let prev = &self.prev;
        let obstacle = &self.obstacle;
        let speed2 = params.speed * params.speed;
        self.next
            .par_chunks_mut(w as usize)
            .enumerate()
            .for_each(|(y, row)| {
                let y = y as i32;
                for (x, out) in row.iter_mut().enumerate() {
                    let x = x as i32;
                    let i = clamp_idx(x, y, w, h);
                    if obstacle[i] > 0.5 {
                        *out = 0.0;
                        continue;
                    }
                    let c = curr[i];
                    let lap = curr[clamp_idx(x - 1, y, w, h)]
                        + curr[clamp_idx(x + 1, y, w, h)]
                        + curr[clamp_idx(x, y - 1, w, h)]
                        + curr[clamp_idx(x, y + 1, w, h)]
                        - 4.0 * c;
                    let mut v = (2.0 * c - prev[i] + speed2 * lap) * params.damping;
                    if params.inject_strength != 0.0 {
                        let dx = x as f32 - params.inject_x;
                        let dy = y as f32 - params.inject_y;
                        let r2 = (params.inject_radius * params.inject_radius).max(1.0);
                        v += params.inject_strength * (-(dx * dx + dy * dy) / r2).exp();
                    }
                    if params.osc_value != 0.0 {
                        let dx = x as f32 - params.osc_x;
                        let dy = y as f32 - params.osc_y;
                        let r2 = (params.osc_radius * params.osc_radius).max(1.0);
                        v += params.osc_value * (-(dx * dx + dy * dy) / r2).exp();
                    }
                    *out = v;
                }
            });
        // Rotate buffers: next -> curr, curr -> prev, prev -> scratch.
        std::mem::swap(&mut self.curr, &mut self.next);
        std::mem::swap(&mut self.prev, &mut self.next);
    }

    /// Colour mapping matching wave.wgsl display output.
    pub fn render_rgba(&self, out: &mut Vec<u8>) {
        out.resize((self.width * self.height * 4) as usize, 0);
        out.par_chunks_mut(4)
            .enumerate()
            .for_each(|(i, px)| {
                if self.obstacle[i] > 0.5 {
                    px[0] = to_byte(0.35);
                    px[1] = to_byte(0.35);
                    px[2] = to_byte(0.38);
                } else {
                    let v = self.curr[i];
                    px[0] = to_byte(v * 1.6);
                    px[1] = to_byte(v.abs() * 0.35);
                    px[2] = to_byte(-v * 1.6);
                }
                px[3] = 255;
            });
    }

}

// ---------------------------------------------------------------- Fluid

fn sample2(data: &[[f32; 2]], px: f32, py: f32, w: u32, h: u32) -> [f32; 2] {
    let x0 = px.floor() as i32;
    let y0 = py.floor() as i32;
    let fx = px - x0 as f32;
    let fy = py - y0 as f32;
    let a = data[clamp_idx(x0, y0, w, h)];
    let b = data[clamp_idx(x0 + 1, y0, w, h)];
    let c = data[clamp_idx(x0, y0 + 1, w, h)];
    let d = data[clamp_idx(x0 + 1, y0 + 1, w, h)];
    [
        (a[0] * (1.0 - fx) + b[0] * fx) * (1.0 - fy) + (c[0] * (1.0 - fx) + d[0] * fx) * fy,
        (a[1] * (1.0 - fx) + b[1] * fx) * (1.0 - fy) + (c[1] * (1.0 - fx) + d[1] * fx) * fy,
    ]
}

fn sample4(data: &[[f32; 4]], px: f32, py: f32, w: u32, h: u32) -> [f32; 4] {
    let x0 = px.floor() as i32;
    let y0 = py.floor() as i32;
    let fx = px - x0 as f32;
    let fy = py - y0 as f32;
    let a = data[clamp_idx(x0, y0, w, h)];
    let b = data[clamp_idx(x0 + 1, y0, w, h)];
    let c = data[clamp_idx(x0, y0 + 1, w, h)];
    let d = data[clamp_idx(x0 + 1, y0 + 1, w, h)];
    let mut out = [0.0; 4];
    for k in 0..4 {
        out[k] = (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy)
            + (c[k] * (1.0 - fx) + d[k] * fx) * fy;
    }
    out
}

pub struct CpuFluidSim {
    pub width: u32,
    pub height: u32,
    vel: Vec<[f32; 2]>,
    vel_next: Vec<[f32; 2]>,
    dye: Vec<[f32; 4]>,
    dye_next: Vec<[f32; 4]>,
    pressure: [Vec<f32>; 2],
    divergence: Vec<f32>,
    curl: Vec<f32>,
    obstacle: Vec<f32>,
    /// Tracer particles advected by the velocity field (v0.5).
    particles: Vec<CpuParticle>,
    /// Frame counter feeding the respawn hash.
    particle_frame: u32,
}

/// One tracer particle (CPU mirror of the GPU vec4 layout:
/// position, age, last sampled speed).
#[derive(Clone, Copy, Debug)]
pub struct CpuParticle {
    pub pos: [f32; 2],
    pub age: f32,
    pub speed: f32,
}

/// Deterministic hash -> [0, 1) for particle respawn positions.
/// Same integer hash as fluid_particles.wgsl.
fn particle_hash01(seed: u32, frame: u32, salt: u32) -> f32 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(frame.wrapping_mul(0x85EB_CA6B))
        .wrapping_add(salt.wrapping_mul(0x27D4_EB2F));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Particle colour: white, or a blue->red speed ramp
/// (t = clamp(speed / 60)). Mirrors fluid_particle_draw.wgsl.
pub fn particle_color(speed: f32, by_speed: bool) -> [u8; 3] {
    if !by_speed {
        return [255, 255, 255];
    }
    let t = (speed / 60.0).clamp(0.0, 1.0);
    [
        to_byte(0.2 + 0.8 * t),
        to_byte(0.4 + 0.3 * (1.0 - t)),
        to_byte(1.0 - 0.9 * t),
    ]
}

impl CpuFluidSim {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width * height) as usize;
        Self {
            width,
            height,
            vel: vec![[0.0; 2]; n],
            vel_next: vec![[0.0; 2]; n],
            dye: vec![[0.0; 4]; n],
            dye_next: vec![[0.0; 4]; n],
            pressure: [vec![0.0; n], vec![0.0; n]],
            divergence: vec![0.0; n],
            curl: vec![0.0; n],
            obstacle: vec![0.0; n],
            particles: Vec::new(),
            particle_frame: 0,
        }
    }

    pub fn set_obstacles(&mut self, data: &[f32]) {
        self.obstacle.copy_from_slice(data);
    }

    pub fn clear(&mut self) {
        self.vel.par_iter_mut().for_each(|v| *v = [0.0; 2]);
        self.dye.par_iter_mut().for_each(|v| *v = [0.0; 4]);
        self.pressure[0].par_iter_mut().for_each(|v| *v = 0.0);
        self.pressure[1].par_iter_mut().for_each(|v| *v = 0.0);
        self.divergence.par_iter_mut().for_each(|v| *v = 0.0);
        self.curl.par_iter_mut().for_each(|v| *v = 0.0);
    }

    /// Diagnostic helper, exercised by the unit tests.
    #[allow(dead_code)]
    pub fn total_dye(&self) -> f32 {
        self.dye.iter().map(|d| d[0] + d[1] + d[2]).sum()
    }

    /// Dye-mass-weighted mean x position (cells). Diagnostic
    /// helper, exercised by the emitter unit tests.
    #[allow(dead_code)]
    pub fn dye_centroid_x(&self) -> f32 {
        let w = self.width as usize;
        let (mut mass, mut moment) = (0.0f64, 0.0f64);
        for (i, d) in self.dye.iter().enumerate() {
            let m = (d[0] + d[1] + d[2]) as f64;
            mass += m;
            moment += m * (i % w) as f64;
        }
        if mass > 0.0 {
            (moment / mass) as f32
        } else {
            0.0
        }
    }

    /// Diagnostic helper, exercised by the unit tests.
    #[allow(dead_code)]
    pub fn all_finite(&self) -> bool {
        self.vel.iter().all(|v| v[0].is_finite() && v[1].is_finite())
            && self.dye.iter().all(|d| d.iter().all(|v| v.is_finite()))
    }

    /// (Re)initialise the particle set: `count` particles at
    /// hash-random positions with staggered ages, so respawns do
    /// not happen all at once. Mirrors the GPU initial buffer.
    pub fn reset_particles(&mut self, count: usize) {
        let (w, h) = (self.width as f32, self.height as f32);
        self.particles = (0..count)
            .map(|i| CpuParticle {
                pos: [
                    particle_hash01(i as u32, 0, 0) * w,
                    particle_hash01(i as u32, 0, 1) * h,
                ],
                age: particle_hash01(i as u32, 0, 2) * 2.0,
                speed: 0.0,
            })
            .collect();
    }

    /// Current particle count.
    #[allow(dead_code)]
    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    /// Read-only particle access (tests / diagnostics).
    #[allow(dead_code)]
    pub fn particles(&self) -> &[CpuParticle] {
        &self.particles
    }

    /// Overwrite one particle (tests / diagnostics).
    #[allow(dead_code)]
    pub fn set_particle(&mut self, i: usize, pos: [f32; 2], age: f32) {
        if let Some(p) = self.particles.get_mut(i) {
            p.pos = pos;
            p.age = age;
        }
    }

    /// Set a uniform velocity field (tests / diagnostics).
    #[allow(dead_code)]
    pub fn set_uniform_velocity(&mut self, vx: f32, vy: f32) {
        self.vel.par_iter_mut().for_each(|v| *v = [vx, vy]);
    }

    /// Advance the particles by one fluid step: RK2 (midpoint)
    /// advection with bilinear velocity sampling, age += dt.
    /// Particles older than `lifetime`, outside the domain, or
    /// inside an obstacle respawn at a hash-random position
    /// (seed = particle index, frame = step counter).
    pub fn advect_particles(&mut self, dt: f32, lifetime: f32) {
        if self.particles.is_empty() {
            return;
        }
        let (w, h) = (self.width, self.height);
        let (wf, hf) = (w as f32, h as f32);
        let frame = self.particle_frame;
        let vel = &self.vel;
        let obstacle = &self.obstacle;
        self.particles
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, p)| {
                let k1 = sample2(vel, p.pos[0], p.pos[1], w, h);
                let mid = [p.pos[0] + 0.5 * dt * k1[0], p.pos[1] + 0.5 * dt * k1[1]];
                let k2 = sample2(vel, mid[0], mid[1], w, h);
                p.pos[0] += dt * k2[0];
                p.pos[1] += dt * k2[1];
                p.speed = (k2[0] * k2[0] + k2[1] * k2[1]).sqrt();
                p.age += dt;
                let out = p.pos[0] < 0.0 || p.pos[0] >= wf || p.pos[1] < 0.0 || p.pos[1] >= hf;
                let in_wall = !out
                    && obstacle[clamp_idx(p.pos[0] as i32, p.pos[1] as i32, w, h)] > 0.5;
                if p.age > lifetime || out || in_wall {
                    // Respawn: try a few hash salts to avoid walls.
                    let mut placed = false;
                    for salt in 0..4u32 {
                        let nx = particle_hash01(i as u32, frame, salt * 2) * wf;
                        let ny = particle_hash01(i as u32, frame, salt * 2 + 1) * hf;
                        if obstacle[clamp_idx(nx as i32, ny as i32, w, h)] <= 0.5 {
                            p.pos = [nx, ny];
                            placed = true;
                            break;
                        }
                    }
                    if !placed {
                        p.pos = [
                            particle_hash01(i as u32, frame, 0) * wf,
                            particle_hash01(i as u32, frame, 1) * hf,
                        ];
                    }
                    p.age = 0.0;
                    p.speed = 0.0;
                }
            });
        self.particle_frame = self.particle_frame.wrapping_add(1);
    }

    /// One step, mirroring the fluid WGSL pass order in fluid.rs:
    /// splat -> advect vel -> advect dye -> divergence -> pressure
    /// Jacobi (caller-chosen even count) -> gradient subtraction ->
    /// optional vorticity confinement.
    pub fn step(&mut self, params: &FluidParams, pressure_iterations: u32) {
        let (w, h) = (self.width, self.height);
        let wu = w as usize;

        // 0. Pressure cleared each step (GPU clears both buffers).
        self.pressure[0].par_iter_mut().for_each(|v| *v = 0.0);
        self.pressure[1].par_iter_mut().for_each(|v| *v = 0.0);

        // 1. Splat (manual mouse) + emitters (v0.7), in place.
        // Mirrors fluid_splat.wgsl exactly, including the emitter
        // pulse phase test and the fall < 0.001 cutoff.
        if params.splat_active != 0.0 || params.any_emitter_enabled() {
            let splat_on = params.splat_active != 0.0;
            let r2 = (params.splat_radius * params.splat_radius).max(1.0);
            let (sx, sy) = (params.splat_x, params.splat_y);
            let (sdx, sdy) = (params.splat_dx, params.splat_dy);
            let (sr, sg, sb) = (params.splat_r, params.splat_g, params.splat_b);
            let gain = params.dt * 60.0;
            let sim_time = params.emitter_sim_time;
            // Pre-resolve which emitters inject this step.
            let mut emitters: Vec<(f32, f32, f32, f32, f32, f32, [f32; 3], f32)> = Vec::new();
            for em in params.emitters.iter() {
                if em.active[0] == 0.0 {
                    continue;
                }
                if em.active[1] != 0.0 {
                    let period = em.misc[2];
                    if period > 0.0 && (sim_time / period).fract() >= em.misc[3] {
                        continue;
                    }
                }
                emitters.push((
                    em.pos_dir[0],
                    em.pos_dir[1],
                    em.pos_dir[2],
                    em.pos_dir[3],
                    (em.misc[0] * em.misc[0]).max(1.0),
                    em.misc[1],
                    [em.color[0], em.color[1], em.color[2]],
                    em.color[3],
                ));
            }
            self.vel
                .par_chunks_mut(wu)
                .zip(self.dye.par_chunks_mut(wu))
                .enumerate()
                .for_each(|(y, (vrow, drow))| {
                    for x in 0..wu {
                        let px = x as f32;
                        let py = y as f32;
                        if splat_on {
                            let dx = px - sx;
                            let dy = py - sy;
                            let fall = (-(dx * dx + dy * dy) / r2).exp();
                            vrow[x][0] += sdx * fall * 220.0;
                            vrow[x][1] += sdy * fall * 220.0;
                            drow[x][0] += sr * fall * 0.9;
                            drow[x][1] += sg * fall * 0.9;
                            drow[x][2] += sb * fall * 0.9;
                            drow[x][3] += fall * 0.9;
                        }
                        for &(ex, ey, edx, edy, er2, speed, color, amount) in &emitters {
                            let dx = px - ex;
                            let dy = py - ey;
                            let fall = (-(dx * dx + dy * dy) / er2).exp();
                            if fall < 0.001 {
                                continue;
                            }
                            let vf = speed * fall * gain * crate::fluid::EMITTER_VEL_GAIN;
                            vrow[x][0] += edx * vf;
                            vrow[x][1] += edy * vf;
                            let df = amount * fall * gain * crate::fluid::EMITTER_DYE_GAIN;
                            drow[x][0] += color[0] * df;
                            drow[x][1] += color[1] * df;
                            drow[x][2] += color[2] * df;
                            drow[x][3] += df;
                        }
                    }
                });
        }

        // 2. Advect velocity (semi-Lagrangian, bilinear).
        {
            let vel = &self.vel;
            let dt = params.dt;
            let diss = params.vel_dissipation;
            self.vel_next
                .par_chunks_mut(wu)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, out) in row.iter_mut().enumerate() {
                        let v = vel[y * wu + x];
                        let s = sample2(vel, x as f32 - dt * v[0], y as f32 - dt * v[1], w, h);
                        *out = [s[0] * diss, s[1] * diss];
                    }
                });
        }
        std::mem::swap(&mut self.vel, &mut self.vel_next);

        // 3. Advect dye using the new velocity.
        {
            let dye = &self.dye;
            let vel = &self.vel;
            let dt = params.dt;
            let diss = params.dye_dissipation;
            self.dye_next
                .par_chunks_mut(wu)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, out) in row.iter_mut().enumerate() {
                        let v = vel[y * wu + x];
                        let s = sample4(dye, x as f32 - dt * v[0], y as f32 - dt * v[1], w, h);
                        *out = [s[0] * diss, s[1] * diss, s[2] * diss, s[3] * diss];
                    }
                });
        }
        std::mem::swap(&mut self.dye, &mut self.dye_next);

        // 4. Divergence.
        {
            let vel = &self.vel;
            let obstacle = &self.obstacle;
            self.divergence
                .par_chunks_mut(wu)
                .enumerate()
                .for_each(|(y, row)| {
                    let y = y as i32;
                    for (x, out) in row.iter_mut().enumerate() {
                        let x = x as i32;
                        let i = clamp_idx(x, y, w, h);
                        if obstacle[i] > 0.5 {
                            *out = 0.0;
                        } else {
                            let l = vel[clamp_idx(x - 1, y, w, h)][0];
                            let r = vel[clamp_idx(x + 1, y, w, h)][0];
                            let b = vel[clamp_idx(x, y - 1, w, h)][1];
                            let t = vel[clamp_idx(x, y + 1, w, h)][1];
                            *out = -0.5 * ((r - l) + (t - b));
                        }
                    }
                });
        }

        // 5. Pressure Jacobi (even count -> result returns to pressure[0]).
        let mut p_cur = 0usize;
        for _ in 0..pressure_iterations {
            let (lo, hi) = self.pressure.split_at_mut(1);
            let (pin, pout): (&Vec<f32>, &mut Vec<f32>) = if p_cur == 0 {
                (&lo[0], &mut hi[0])
            } else {
                (&hi[0], &mut lo[0])
            };
            let div = &self.divergence;
            pout.par_chunks_mut(wu).enumerate().for_each(|(y, row)| {
                let y = y as i32;
                for (x, out) in row.iter_mut().enumerate() {
                    let x = x as i32;
                    let l = pin[clamp_idx(x - 1, y, w, h)];
                    let r = pin[clamp_idx(x + 1, y, w, h)];
                    let b = pin[clamp_idx(x, y - 1, w, h)];
                    let t = pin[clamp_idx(x, y + 1, w, h)];
                    *out = (l + r + b + t + div[clamp_idx(x, y, w, h)]) * 0.25;
                }
            });
            p_cur = 1 - p_cur;
        }

        // 6. Gradient subtraction.
        {
            let pressure = &self.pressure[0];
            let obstacle = &self.obstacle;
            self.vel
                .par_chunks_mut(wu)
                .enumerate()
                .for_each(|(y, row)| {
                    let y = y as i32;
                    for (x, out) in row.iter_mut().enumerate() {
                        let x = x as i32;
                        let i = clamp_idx(x, y, w, h);
                        if obstacle[i] > 0.5 {
                            *out = [0.0, 0.0];
                        } else {
                            let l = pressure[clamp_idx(x - 1, y, w, h)];
                            let r = pressure[clamp_idx(x + 1, y, w, h)];
                            let b = pressure[clamp_idx(x, y - 1, w, h)];
                            let t = pressure[clamp_idx(x, y + 1, w, h)];
                            out[0] -= 0.5 * (r - l);
                            out[1] -= 0.5 * (t - b);
                        }
                    }
                });
        }

        // 7. Vorticity confinement (mirrors fluid_curl.wgsl +
        // fluid_vorticity.wgsl): curl -> N = normalize(grad|curl|),
        // force = strength * (N x curl) * dt added to velocity.
        if params.vorticity_strength != 0.0 {
            {
                let vel = &self.vel;
                self.curl
                    .par_chunks_mut(wu)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let y = y as i32;
                        for (x, out) in row.iter_mut().enumerate() {
                            let x = x as i32;
                            let r = vel[clamp_idx(x + 1, y, w, h)];
                            let l = vel[clamp_idx(x - 1, y, w, h)];
                            let t = vel[clamp_idx(x, y + 1, w, h)];
                            let b = vel[clamp_idx(x, y - 1, w, h)];
                            *out = 0.5 * ((r[1] - l[1]) - (t[0] - b[0]));
                        }
                    });
            }
            let curl = &self.curl;
            let obstacle = &self.obstacle;
            let strength = params.vorticity_strength;
            let dt = params.dt;
            self.vel
                .par_chunks_mut(wu)
                .enumerate()
                .for_each(|(y, row)| {
                    let y = y as i32;
                    for (x, out) in row.iter_mut().enumerate() {
                        let x = x as i32;
                        let i = clamp_idx(x, y, w, h);
                        if obstacle[i] > 0.5 {
                            continue;
                        }
                        let gx = 0.5
                            * (curl[clamp_idx(x + 1, y, w, h)].abs()
                                - curl[clamp_idx(x - 1, y, w, h)].abs());
                        let gy = 0.5
                            * (curl[clamp_idx(x, y + 1, w, h)].abs()
                                - curl[clamp_idx(x, y - 1, w, h)].abs());
                        let len = (gx * gx + gy * gy).sqrt().max(1e-5);
                        let (nx, ny) = (gx / len, gy / len);
                        let omega = curl[i];
                        out[0] += strength * ny * omega * dt;
                        out[1] += strength * (-nx) * omega * dt;
                    }
                });
        }
    }

    /// Colour mapping matching fluid_display.wgsl (dye rgb, grey
    /// walls), with the tracer particles stamped on top as bright
    /// points when enabled.
    pub fn render_rgba(&self, out: &mut Vec<u8>, particles_on: bool, color_by_speed: bool) {
        out.resize((self.width * self.height * 4) as usize, 0);
        out.par_chunks_mut(4)
            .enumerate()
            .for_each(|(i, px)| {
                if self.obstacle[i] > 0.5 {
                    px[0] = to_byte(0.35);
                    px[1] = to_byte(0.35);
                    px[2] = to_byte(0.38);
                } else {
                    let d = self.dye[i];
                    px[0] = to_byte(d[0]);
                    px[1] = to_byte(d[1]);
                    px[2] = to_byte(d[2]);
                }
                px[3] = 255;
            });
        if particles_on {
            for p in &self.particles {
                let x = p.pos[0].floor() as i32;
                let y = p.pos[1].floor() as i32;
                if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
                    continue;
                }
                let i = (y as usize * self.width as usize + x as usize) * 4;
                let c = particle_color(p.speed, color_by_speed);
                out[i] = c[0];
                out[i + 1] = c[1];
                out[i + 2] = c[2];
                out[i + 3] = 255;
            }
        }
    }
}

// ---------------------------------------------------------------- Acoustic

/// CPU FDTD acoustic solver mirroring src/shaders/acoustic.wgsl:
/// leapfrog wave update with the physical per-axis coefficients,
/// plus the v0.5 2-band material boundary loss — free cells next to
/// a wall (or on the outer boundary) run their new pressure
/// through the one-pole low/high split of `boundary_filter_step`
/// with the neighbouring wall material's (alpha_low, alpha_high).
/// When a cell touches several walls the first found wins
/// (left, right, down, up — same order as the shader).
pub struct CpuAcousticSim {
    pub width: u32,
    pub height: u32,
    curr: Vec<f32>,
    prev: Vec<f32>,
    next: Vec<f32>,
    obstacle: Vec<f32>,
    /// Material id per cell (only obstacle cells are read).
    material_map: Vec<u8>,
    /// (alpha_low, alpha_high) per material id.
    materials: Vec<(f32, f32)>,
    /// Material id applied at the outer boundary.
    outer_material: usize,
    /// Precomputed boundary bytes per cell (v0.7, see
    /// acoustic::boundary_bytes_2d): 0 = interior, 1 = wall,
    /// v >= 2 = boundary cell with material id v - 2. Rebuilt
    /// whenever obstacles/materials change.
    boundary: Vec<u8>,
    /// One-pole filter state per cell (boundary cells only).
    filter_state: Vec<f32>,
}

impl CpuAcousticSim {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width * height) as usize;
        let mut sim = Self {
            width,
            height,
            curr: vec![0.0; n],
            prev: vec![0.0; n],
            next: vec![0.0; n],
            obstacle: vec![0.0; n],
            material_map: vec![0; n],
            materials: crate::acoustic::material_presets()
                .iter()
                .map(|m| (m.alpha_low(), m.alpha_high()))
                .collect(),
            outer_material: 0,
            boundary: vec![crate::acoustic::BOUNDARY_INTERIOR; n],
            filter_state: vec![0.0; n],
        };
        sim.recompute_boundary();
        sim
    }

    pub fn set_obstacles(&mut self, data: &[f32]) {
        self.obstacle.copy_from_slice(data);
        self.recompute_boundary();
    }

    /// Set the per-cell material ids (same length as the grid).
    pub fn set_material_map(&mut self, data: &[u8]) {
        if data.len() == self.material_map.len() {
            self.material_map.copy_from_slice(data);
            self.recompute_boundary();
        }
    }

    /// Set the material table ((alpha_low, alpha_high) per id) and
    /// the material id used at the outer boundary.
    pub fn set_materials(&mut self, table: Vec<(f32, f32)>, outer_material: usize) {
        if !table.is_empty() {
            self.materials = table;
            self.outer_material = outer_material.min(self.materials.len() - 1);
            self.recompute_boundary();
        }
    }

    /// Rebuild the per-cell boundary bytes from the current
    /// obstacle/material state (shared definition with the GPU
    /// path, see acoustic::boundary_bytes_2d).
    fn recompute_boundary(&mut self) {
        self.boundary = crate::acoustic::boundary_bytes_2d(
            &self.obstacle,
            &self.material_map,
            self.outer_material,
            self.width,
            self.height,
        );
    }

    /// Current precomputed boundary bytes (diagnostics / tests).
    #[allow(dead_code)]
    pub fn boundary_bytes(&self) -> &[u8] {
        &self.boundary
    }

    pub fn clear(&mut self) {
        for buf in [&mut self.curr, &mut self.prev, &mut self.next] {
            buf.par_iter_mut().for_each(|v| *v = 0.0);
        }
        self.filter_state.par_iter_mut().for_each(|v| *v = 0.0);
    }

    pub fn probe(&self, x: u32, y: u32) -> f32 {
        let x = x.min(self.width - 1);
        let y = y.min(self.height - 1);
        self.curr[(y * self.width + x) as usize]
    }

    /// Total field energy (sum of squares of the current field).
    /// Diagnostic helper, exercised by the unit tests.
    #[allow(dead_code)]
    pub fn energy(&self) -> f64 {
        self.curr.iter().map(|v| (*v as f64) * (*v as f64)).sum()
    }

    pub fn step(&mut self, params: &AcousticParams) {
        let (w, h) = (self.width, self.height);
        let curr = &self.curr;
        let prev = &self.prev;
        let boundary = &self.boundary;
        let materials = &self.materials;
        let (coef_x, coef_y) = (params.coef_x, params.coef_y);
        let filter_k = params.filter_k;
        // filter_state is updated in place alongside `next`: zip the
        // two row-chunk iterators so each thread owns its rows.
        self.next
            .par_chunks_mut(w as usize)
            .zip(self.filter_state.par_chunks_mut(w as usize))
            .enumerate()
            .for_each(|(y, (row, srow))| {
                let y = y as i32;
                for (x, out) in row.iter_mut().enumerate() {
                    let x = x as i32;
                    let i = clamp_idx(x, y, w, h);
                    let bbyte = boundary[i];
                    if bbyte == crate::acoustic::BOUNDARY_WALL {
                        *out = 0.0;
                        continue;
                    }
                    let c = curr[i];
                    let lap_x = curr[clamp_idx(x - 1, y, w, h)]
                        + curr[clamp_idx(x + 1, y, w, h)]
                        - 2.0 * c;
                    let lap_y = curr[clamp_idx(x, y - 1, w, h)]
                        + curr[clamp_idx(x, y + 1, w, h)]
                        - 2.0 * c;
                    let mut v = 2.0 * c - prev[i] + coef_x * lap_x + coef_y * lap_y;
                    if params.inject_strength != 0.0 {
                        let dx = x as f32 - params.inject_x;
                        let dy = y as f32 - params.inject_y;
                        let r2 = (params.inject_radius * params.inject_radius).max(1.0);
                        v += params.inject_strength * (-(dx * dx + dy * dy) / r2).exp();
                    }
                    if params.osc_value != 0.0 {
                        let dx = x as f32 - params.osc_x;
                        let dy = y as f32 - params.osc_y;
                        let r2 = (params.osc_radius * params.osc_radius).max(1.0);
                        v += params.osc_value * (-(dx * dx + dy * dy) / r2).exp();
                    }
                    if let Some(mat_id) = crate::acoustic::boundary_byte_material(bbyte) {
                        let (alpha_low, alpha_high) = materials
                            .get(mat_id)
                            .copied()
                            .unwrap_or((0.0, 0.0));
                        v = crate::acoustic::boundary_filter_step(
                            &mut srow[x as usize],
                            v,
                            filter_k,
                            alpha_low,
                            alpha_high,
                        );
                    }
                    *out = v;
                }
            });
        std::mem::swap(&mut self.curr, &mut self.next);
        std::mem::swap(&mut self.prev, &mut self.next);
    }

    /// Colour mapping matching acoustic.wgsl display output.
    pub fn render_rgba(&self, out: &mut Vec<u8>) {
        out.resize((self.width * self.height * 4) as usize, 0);
        out.par_chunks_mut(4)
            .enumerate()
            .for_each(|(i, px)| {
                if self.obstacle[i] > 0.5 {
                    px[0] = to_byte(0.35);
                    px[1] = to_byte(0.35);
                    px[2] = to_byte(0.38);
                } else {
                    let v = self.curr[i];
                    px[0] = to_byte(v * 1.6);
                    px[1] = to_byte(v.abs() * 0.35);
                    px[2] = to_byte(-v * 1.6);
                }
                px[3] = 255;
            });
    }
}

// ---------------------------------------------------------------- Acoustic 3D

fn clamp_idx3(x: i32, y: i32, z: i32, n: u32) -> usize {
    let m = n as i32 - 1;
    let cx = x.clamp(0, m) as usize;
    let cy = y.clamp(0, m) as usize;
    let cz = z.clamp(0, m) as usize;
    (cz * n as usize + cy) * n as usize + cx
}

/// CPU 3D FDTD acoustic solver mirroring src/shaders/acoustic3d.wgsl
/// (v0.6): 7-point leapfrog stencil with per-axis coefficients and
/// the same 2-band material boundary loss. Voxels are one byte
/// each (0 = air, v > 0 = wall with material id v - 1); the six
/// outer room faces carry their own materials. Neighbour search
/// order for the boundary material: -x, +x, -y, +y, -z, +z, then
/// faces x-, x+, y-, y+, z-, z+ (identical to the shader). Steps
/// run Rayon-parallel over z-planes.
pub struct CpuAcoustic3dSim {
    pub n: u32,
    curr: Vec<f32>,
    prev: Vec<f32>,
    next: Vec<f32>,
    voxels: Vec<u8>,
    /// (alpha_low, alpha_high) per material id.
    materials: Vec<(f32, f32)>,
    /// Material ids of the six outer faces [x-, x+, y-, y+, z-, z+].
    face_materials: [usize; 6],
    /// Precomputed boundary bytes per voxel (v0.7, see
    /// acoustic::boundary_bytes_3d): 0 = interior, 1 = wall,
    /// v >= 2 = boundary voxel with material id v - 2. Rebuilt
    /// whenever voxels/materials/faces change.
    boundary: Vec<u8>,
    /// One-pole filter state per voxel (boundary voxels only).
    filter_state: Vec<f32>,
}

impl CpuAcoustic3dSim {
    pub fn new(n: u32) -> Self {
        let cells = (n as usize) * (n as usize) * (n as usize);
        let mut sim = Self {
            n,
            curr: vec![0.0; cells],
            prev: vec![0.0; cells],
            next: vec![0.0; cells],
            voxels: vec![0; cells],
            materials: crate::acoustic::material_presets()
                .iter()
                .map(|m| (m.alpha_low(), m.alpha_high()))
                .collect(),
            face_materials: [0; 6],
            boundary: vec![crate::acoustic::BOUNDARY_INTERIOR; cells],
            filter_state: vec![0.0; cells],
        };
        sim.recompute_boundary();
        sim
    }

    pub fn set_voxels(&mut self, data: &[u8]) {
        if data.len() == self.voxels.len() {
            self.voxels.copy_from_slice(data);
            self.recompute_boundary();
        }
    }

    /// Set the material table ((alpha_low, alpha_high) per id) and
    /// the six outer-face material ids.
    pub fn set_materials(&mut self, table: Vec<(f32, f32)>, face_materials: [usize; 6]) {
        if !table.is_empty() {
            self.materials = table;
            let last = self.materials.len() - 1;
            self.face_materials = face_materials.map(|f| f.min(last));
            self.recompute_boundary();
        }
    }

    /// Rebuild the boundary bytes (shared definition with the GPU
    /// path, see acoustic::boundary_bytes_3d).
    fn recompute_boundary(&mut self) {
        self.boundary =
            crate::acoustic::boundary_bytes_3d(&self.voxels, &self.face_materials, self.n);
    }

    /// Current precomputed boundary bytes (diagnostics / tests).
    #[allow(dead_code)]
    pub fn boundary_bytes(&self) -> &[u8] {
        &self.boundary
    }

    pub fn clear(&mut self) {
        for buf in [&mut self.curr, &mut self.prev, &mut self.next] {
            buf.par_iter_mut().for_each(|v| *v = 0.0);
        }
        self.filter_state.par_iter_mut().for_each(|v| *v = 0.0);
    }

    pub fn probe(&self, x: u32, y: u32, z: u32) -> f32 {
        self.curr[clamp_idx3(x as i32, y as i32, z as i32, self.n)]
    }

    /// Total field energy (sum of squares of the current field).
    /// Diagnostic helper, exercised by the unit tests.
    #[allow(dead_code)]
    pub fn energy(&self) -> f64 {
        self.curr.iter().map(|v| (*v as f64) * (*v as f64)).sum()
    }

    /// Overwrite the current field (diagnostics / tests).
    #[allow(dead_code)]
    pub fn set_curr(&mut self, values: &[f32]) {
        if values.len() == self.curr.len() {
            self.curr.copy_from_slice(values);
        }
    }

    /// Extract the current field's slice (n x n, row-major).
    pub fn curr_slice(&self, plane: crate::acoustic::SlicePlane, index: u32) -> Vec<f32> {
        crate::acoustic::extract_slice(&self.curr, self.n, plane, index)
    }

    pub fn step(&mut self, params: &crate::acoustic::Acoustic3dParams) {
        let n = self.n;
        let plane = (n as usize) * (n as usize);
        let curr = &self.curr;
        let prev = &self.prev;
        let boundary = &self.boundary;
        let materials = &self.materials;
        let (coef_x, coef_y, coef_z) = (params.coef_x, params.coef_y, params.coef_z);
        let filter_k = params.filter_k;
        self.next
            .par_chunks_mut(plane)
            .zip(self.filter_state.par_chunks_mut(plane))
            .enumerate()
            .for_each(|(z, (slab, sslab))| {
                let z = z as i32;
                for (j, out) in slab.iter_mut().enumerate() {
                    let x = (j % n as usize) as i32;
                    let y = (j / n as usize) as i32;
                    let i = clamp_idx3(x, y, z, n);
                    let bbyte = boundary[i];
                    if bbyte == crate::acoustic::BOUNDARY_WALL {
                        *out = 0.0;
                        continue;
                    }
                    let c = curr[i];
                    let lap_x = curr[clamp_idx3(x - 1, y, z, n)]
                        + curr[clamp_idx3(x + 1, y, z, n)]
                        - 2.0 * c;
                    let lap_y = curr[clamp_idx3(x, y - 1, z, n)]
                        + curr[clamp_idx3(x, y + 1, z, n)]
                        - 2.0 * c;
                    let lap_z = curr[clamp_idx3(x, y, z - 1, n)]
                        + curr[clamp_idx3(x, y, z + 1, n)]
                        - 2.0 * c;
                    let mut v = 2.0 * c - prev[i]
                        + coef_x * lap_x
                        + coef_y * lap_y
                        + coef_z * lap_z;
                    if params.inject_strength != 0.0 {
                        let dx = x as f32 - params.inject_x;
                        let dy = y as f32 - params.inject_y;
                        let dz = z as f32 - params.inject_z;
                        let r2 = (params.inject_radius * params.inject_radius).max(1.0);
                        v += params.inject_strength
                            * (-(dx * dx + dy * dy + dz * dz) / r2).exp();
                    }
                    if params.osc_value != 0.0 {
                        let dx = x as f32 - params.osc_x;
                        let dy = y as f32 - params.osc_y;
                        let dz = z as f32 - params.osc_z;
                        let r2 = (params.osc_radius * params.osc_radius).max(1.0);
                        v += params.osc_value * (-(dx * dx + dy * dy + dz * dz) / r2).exp();
                    }
                    if let Some(mat_id) = crate::acoustic::boundary_byte_material(bbyte) {
                        let (alpha_low, alpha_high) = materials
                            .get(mat_id)
                            .copied()
                            .unwrap_or((0.0, 0.0));
                        v = crate::acoustic::boundary_filter_step(
                            &mut sslab[j],
                            v,
                            filter_k,
                            alpha_low,
                            alpha_high,
                        );
                    }
                    *out = v;
                }
            });
        std::mem::swap(&mut self.curr, &mut self.next);
        std::mem::swap(&mut self.prev, &mut self.next);
    }

    /// Render the selected slice with the same colour mapping as
    /// acoustic3d.wgsl (walls grey).
    pub fn render_slice_rgba(
        &self,
        plane: crate::acoustic::SlicePlane,
        index: u32,
        out: &mut Vec<u8>,
    ) {
        let n = self.n;
        let slice = self.curr_slice(plane, index);
        out.resize((n as usize) * (n as usize) * 4, 0);
        out.par_chunks_mut(4)
            .enumerate()
            .for_each(|(j, px)| {
                let u = (j % n as usize) as u32;
                let v = (j / n as usize) as u32;
                let (x, y, z) = plane.to_xyz(u, v, index.min(n - 1));
                if self.voxels[clamp_idx3(x as i32, y as i32, z as i32, n)] > 0 {
                    px[0] = to_byte(0.35);
                    px[1] = to_byte(0.35);
                    px[2] = to_byte(0.38);
                } else {
                    let p = slice[j];
                    px[0] = to_byte(p * 1.6);
                    px[1] = to_byte(p.abs() * 0.35);
                    px[2] = to_byte(-p * 1.6);
                }
                px[3] = 255;
            });
    }

    /// Pressure-plane RGBA for the 3D view (v0.8): same colormap as
    /// render_slice_rgba, but alpha follows |p| (see
    /// view3d::pressure_rgba) so quiet areas stay translucent.
    pub fn render_pressure_plane_rgba(
        &self,
        plane: crate::acoustic::SlicePlane,
        index: u32,
        out: &mut Vec<u8>,
    ) {
        let n = self.n;
        let slice = self.curr_slice(plane, index);
        out.resize((n as usize) * (n as usize) * 4, 0);
        out.par_chunks_mut(4)
            .enumerate()
            .for_each(|(j, px)| {
                let u = (j % n as usize) as u32;
                let v = (j / n as usize) as u32;
                let (x, y, z) = plane.to_xyz(u, v, index.min(n - 1));
                let wall =
                    self.voxels[clamp_idx3(x as i32, y as i32, z as i32, n)] > 0;
                px.copy_from_slice(&crate::view3d::pressure_rgba(slice[j], wall));
            });
    }
}

// ---------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;

    fn wave_params(w: u32, h: u32) -> WaveParams {
        let mut p = WaveParams::default();
        p.width = w;
        p.height = h;
        p
    }

    #[test]
    fn wave_pulse_propagates_and_stays_finite() {
        let (w, h) = (64u32, 64u32);
        let mut sim = CpuWaveSim::new(w, h);
        let mut p = wave_params(w, h);
        // Inject a pulse at the centre on the first step only.
        p.inject_x = 32.0;
        p.inject_y = 32.0;
        p.inject_strength = 1.6;
        p.inject_radius = 6.0;
        sim.step(&p);
        let centre = sim.probe(32, 32);
        assert!(centre != 0.0, "centre amplitude must be non-zero after pulse");
        assert!(centre.is_finite());

        p.inject_strength = 0.0;
        for _ in 0..30 {
            sim.step(&p);
        }
        // Wave must have propagated away from the centre.
        let away = sim.probe(42, 32);
        assert!(away != 0.0, "cell away from centre must become non-zero");
        assert!(sim.curr.iter().all(|v| v.is_finite()), "all values finite");
        // Render produces the expected buffer size.
        let mut rgba = Vec::new();
        sim.render_rgba(&mut rgba);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
    }

    #[test]
    fn wave_obstacle_stays_zero() {
        let (w, h) = (32u32, 32u32);
        let mut sim = CpuWaveSim::new(w, h);
        let mut obs = vec![0.0f32; (w * h) as usize];
        obs[(16 * w + 16) as usize] = 1.0;
        sim.set_obstacles(&obs);
        let mut p = wave_params(w, h);
        p.inject_x = 16.0;
        p.inject_y = 16.0;
        p.inject_strength = 1.6;
        sim.step(&p);
        assert_eq!(sim.probe(16, 16), 0.0);
    }

    #[test]
    fn fluid_splat_adds_dye_and_stays_finite() {
        let (w, h) = (64u32, 64u32);
        let mut sim = CpuFluidSim::new(w, h);
        let mut p = FluidParams::default();
        p.width = w;
        p.height = h;
        assert_eq!(sim.total_dye(), 0.0);

        p.splat_active = 1.0;
        p.splat_x = 32.0;
        p.splat_y = 32.0;
        p.splat_dx = 0.5;
        p.splat_dy = 0.25;
        p.splat_radius = 10.0;
        sim.step(&p, 20);
        let after_splat = sim.total_dye();
        assert!(after_splat > 0.0, "splat must increase total dye");
        assert!(sim.all_finite());

        p.splat_active = 0.0;
        for _ in 0..10 {
            sim.step(&p, 20);
        }
        assert!(sim.all_finite(), "velocity/dye stay finite after steps");
        assert!(sim.total_dye() > 0.0, "dye persists (dissipation < 1 but > 0)");

        let mut rgba = Vec::new();
        sim.render_rgba(&mut rgba, false, true);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        assert!(rgba.chunks(4).any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0));
    }

    #[test]
    fn particles_advect_in_uniform_field_and_conserve_count() {
        let (w, h) = (64u32, 64u32);
        let mut sim = CpuFluidSim::new(w, h);
        sim.reset_particles(100);
        assert_eq!(sim.particle_count(), 100);
        sim.set_uniform_velocity(10.0, -5.0);
        sim.set_particle(0, [32.0, 32.0], 0.0);
        let dt = 0.016f32;
        let steps = 100;
        for _ in 0..steps {
            sim.advect_particles(dt, 1e9); // lifetime huge: no respawn
        }
        // RK2 is exact for a uniform field: displacement = v*dt*N.
        let p0 = sim.particles()[0];
        let expected = [32.0 + 10.0 * dt * steps as f32, 32.0 - 5.0 * dt * steps as f32];
        assert!(
            (p0.pos[0] - expected[0]).abs() < 1e-3 && (p0.pos[1] - expected[1]).abs() < 1e-3,
            "particle 0 at {:?}, expected {:?}",
            p0.pos,
            expected
        );
        assert_eq!(sim.particle_count(), 100, "count conserved without respawn");

        // Short lifetime forces respawns; count is still conserved
        // and every particle stays finite and inside the domain.
        for _ in 0..50 {
            sim.advect_particles(dt, 0.05);
        }
        assert_eq!(sim.particle_count(), 100, "count conserved across respawn");
        assert!(sim.particles().iter().all(|p| {
            p.pos[0].is_finite()
                && p.pos[1].is_finite()
                && p.pos[0] >= 0.0
                && p.pos[0] < w as f32
                && p.pos[1] >= 0.0
                && p.pos[1] < h as f32
        }));
        // Rendering with particles on produces bright points.
        let mut rgba = Vec::new();
        sim.render_rgba(&mut rgba, true, false);
        assert!(rgba.chunks(4).any(|px| px[0] == 255 && px[1] == 255 && px[2] == 255));
    }

    #[test]
    fn fluid_vorticity_keeps_values_finite() {
        let (w, h) = (64u32, 64u32);
        let mut sim = CpuFluidSim::new(w, h);
        let mut p = FluidParams::default();
        p.width = w;
        p.height = h;
        p.vorticity_strength = 2.0;
        p.splat_active = 1.0;
        p.splat_x = 32.0;
        p.splat_y = 32.0;
        p.splat_dx = 0.6;
        p.splat_dy = 0.0;
        p.splat_radius = 10.0;
        sim.step(&p, 40);
        p.splat_active = 0.0;
        for _ in 0..10 {
            sim.step(&p, 40);
        }
        assert!(sim.all_finite(), "vorticity confinement must stay finite");
        assert!(sim.total_dye() > 0.0);
    }

    fn emitter_params(w: u32, h: u32, e: crate::fluid::Emitter) -> FluidParams {
        let mut p = FluidParams::default();
        p.width = w;
        p.height = h;
        p.set_emitters(&[e]);
        p
    }

    #[test]
    fn emitter_jet_carries_dye_east() {
        let (w, h) = (64u32, 64u32);
        let mut sim = CpuFluidSim::new(w, h);
        let mut e = crate::fluid::Emitter::new(16.0, 32.0, [1.0, 0.0, 0.0]);
        e.angle_deg = 0.0; // east
        e.speed = 120.0;
        e.radius = 5.0;
        let mut p = emitter_params(w, h, e);
        for step in 0..30 {
            p.emitter_sim_time = step as f32 * p.dt;
            sim.step(&p, 20);
        }
        assert!(sim.total_dye() > 0.0, "emitter must inject dye");
        assert!(sim.all_finite());
        let cx = sim.dye_centroid_x();
        assert!(
            cx > 18.0,
            "dye centroid x ({cx}) must move east of the emitter at x=16"
        );
    }

    #[test]
    fn emitter_pulse_duty_zero_injects_nothing() {
        let (w, h) = (64u32, 64u32);
        let mut sim = CpuFluidSim::new(w, h);
        let mut e = crate::fluid::Emitter::new(16.0, 32.0, [1.0, 0.0, 0.0]);
        e.pulse = true;
        e.period_s = 0.5;
        e.duty = 0.0;
        let mut p = emitter_params(w, h, e);
        for step in 0..30 {
            p.emitter_sim_time = step as f32 * p.dt;
            sim.step(&p, 20);
        }
        assert_eq!(sim.total_dye(), 0.0, "duty 0 must never inject");
        assert!(sim.all_finite());

        // Duty 0.5 with a short period injects during active windows.
        let mut sim2 = CpuFluidSim::new(w, h);
        e.duty = 0.5;
        e.period_s = 0.1;
        let mut p2 = emitter_params(w, h, e);
        for step in 0..30 {
            p2.emitter_sim_time = step as f32 * p2.dt;
            sim2.step(&p2, 20);
        }
        assert!(sim2.total_dye() > 0.0, "pulsed emitter must inject in active windows");
        assert!(sim2.all_finite());
    }

    #[test]
    fn acoustic_material_absorption_reduces_energy() {
        let (w, h) = (64u32, 64u32);
        let presets = crate::acoustic::material_presets();
        let table: Vec<(f32, f32)> = presets
            .iter()
            .map(|m| (m.alpha_low(), m.alpha_high()))
            .collect();
        let run = |outer_material: usize| -> f64 {
            let mut sim = CpuAcousticSim::new(w, h);
            sim.set_materials(table.clone(), outer_material);
            let g = crate::acoustic::acoustic_grid_params(5.0, w);
            let mut p = AcousticParams::default();
            p.width = w;
            p.height = h;
            p.coef_x = g.coef_x;
            p.coef_y = g.coef_y;
            p.filter_k = crate::acoustic::boundary_filter_k(g.dt_s);
            // Single pulse at the centre on the first step.
            p.inject_x = 32.0;
            p.inject_y = 32.0;
            p.inject_strength = 2.0;
            p.inject_radius = 4.0;
            sim.step(&p);
            p.inject_strength = 0.0;
            for _ in 0..400 {
                sim.step(&p);
            }
            sim.energy()
        };
        // Material 7 = 完全反射 (alpha 0/0), 6 = 完全吸収 (alpha 1/1).
        let e_reflective = run(7);
        let e_absorbing = run(6);
        assert!(e_reflective > 0.0, "pulse must put energy into the field");
        assert!(
            e_absorbing < e_reflective,
            "fully-absorbing boundary energy ({e_absorbing}) must be strictly less than reflective ({e_reflective})"
        );
        // Fully reflective material == no boundary loss (the v0.4
        // absorption=0 behaviour): with alpha 0/0 the filter is an
        // exact no-op, so the energy must match a run whose material
        // table is all zeros bit-for-bit.
        let e_zero_table = {
            let mut sim = CpuAcousticSim::new(w, h);
            sim.set_materials(vec![(0.0, 0.0)], 0);
            let g = crate::acoustic::acoustic_grid_params(5.0, w);
            let mut p = AcousticParams::default();
            p.width = w;
            p.height = h;
            p.coef_x = g.coef_x;
            p.coef_y = g.coef_y;
            p.filter_k = crate::acoustic::boundary_filter_k(g.dt_s);
            p.inject_x = 32.0;
            p.inject_y = 32.0;
            p.inject_strength = 2.0;
            p.inject_radius = 4.0;
            sim.step(&p);
            p.inject_strength = 0.0;
            for _ in 0..400 {
                sim.step(&p);
            }
            sim.energy()
        };
        assert!(
            (e_reflective - e_zero_table).abs() / e_zero_table < 1e-9,
            "reflective material must equal zero-loss: {e_reflective} vs {e_zero_table}"
        );
    }

    #[test]
    fn carpet_wall_decays_high_band_faster_than_low_band() {
        // 2 m room at 256: dx = 7.81 mm, f_max ≈ 4390 Hz so the
        // 4 kHz band is representable. Outer boundary = carpet
        // (alpha_low 0.04, alpha_high 0.625). Record the listener
        // IR after a pulse and compare per-band decay: the 4 kHz
        // band's late/early energy ratio must be smaller than the
        // 125 Hz band's (and its T30 shorter when both measurable).
        let grid = 256u32;
        let g = crate::acoustic::acoustic_grid_params_rect(2.0, 2.0, grid);
        assert!(g.f_max_hz > 4000.0, "f_max = {}", g.f_max_hz);
        let presets = crate::acoustic::material_presets();
        let table: Vec<(f32, f32)> = presets
            .iter()
            .map(|m| (m.alpha_low(), m.alpha_high()))
            .collect();
        let listener = (192u32, 100u32);
        let steps = 8000;
        let record_ir = |outer_material: usize| -> Vec<f32> {
            let mut sim = CpuAcousticSim::new(grid, grid);
            sim.set_materials(table.clone(), outer_material);
            let mut p = AcousticParams::default();
            p.width = grid;
            p.height = grid;
            p.coef_x = g.coef_x;
            p.coef_y = g.coef_y;
            p.filter_k = crate::acoustic::boundary_filter_k(g.dt_s);
            p.inject_x = 64.0;
            p.inject_y = 128.0;
            p.inject_strength = 2.0;
            p.inject_radius = 3.0;
            let mut ir = Vec::with_capacity(steps);
            for s in 0..steps {
                if s > 0 {
                    p.inject_strength = 0.0;
                }
                sim.step(&p);
                ir.push(sim.probe(listener.0, listener.1));
            }
            ir
        };
        let fs = g.sample_rate_hz;
        let band_ratio = |ir: &[f32], fc: f32| -> f32 {
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let filtered =
                crate::acoustic::bandpass_filter(ir, fs, fc * inv_sqrt2, fc / inv_sqrt2);
            let third = filtered.len() / 3;
            let e = |slice: &[f32]| -> f64 {
                slice.iter().map(|v| (*v as f64) * (*v as f64)).sum()
            };
            let early = e(&filtered[..third]);
            let late = e(&filtered[2 * third..]);
            (late / early.max(1e-30)) as f32
        };
        let ir_carpet = record_ir(4); // 4 = カーペット
        let ir_reflective = record_ir(7); // 7 = 完全反射
        let ratio_125 = band_ratio(&ir_carpet, 125.0);
        let ratio_4k = band_ratio(&ir_carpet, 4000.0);
        assert!(
            ratio_4k < ratio_125,
            "4 kHz band must decay faster than 125 Hz with carpet: ratios {ratio_4k} vs {ratio_125}"
        );
        // Frequency dependence proper: carpet suppresses the 4 kHz
        // late energy (relative to the reflective room) much more
        // than the 125 Hz late energy. (Band T30s are not asserted
        // here: at this record length the Schroeder -5..-35 slope
        // is dominated by geometric spreading, which is
        // frequency-independent; the late-energy ratio is the
        // robust observable for the boundary absorption.)
        let reduction_125 = ratio_125 / band_ratio(&ir_reflective, 125.0).max(1e-30);
        let reduction_4k = ratio_4k / band_ratio(&ir_reflective, 4000.0).max(1e-30);
        assert!(
            reduction_4k < reduction_125,
            "carpet must suppress 4 kHz more than 125 Hz: reduction factors {reduction_4k} vs {reduction_125}"
        );
        assert!(
            reduction_4k < 1.0,
            "carpet 4 kHz late energy must be below the reflective room's: factor {reduction_4k}"
        );
    }

    fn params3d_for(n: u32, room: f32) -> crate::acoustic::Acoustic3dParams {
        let g = crate::acoustic::acoustic_grid_params_3d(room, room, room, n);
        let mut p = crate::acoustic::Acoustic3dParams::default();
        p.n = n;
        p.coef_x = g.coef_x;
        p.coef_y = g.coef_y;
        p.coef_z = g.coef_z;
        p.filter_k = crate::acoustic::boundary_filter_k(g.dt_s);
        p
    }

    #[test]
    fn acoustic3d_mirror_symmetry() {
        // Cubic room, odd n so the centre voxel is exact. A pulse
        // at the centre must produce mirror-symmetric pressures.
        let n = 65u32;
        let mut sim = CpuAcoustic3dSim::new(n);
        let table: Vec<(f32, f32)> = crate::acoustic::material_presets()
            .iter()
            .map(|m| (m.alpha_low(), m.alpha_high()))
            .collect();
        sim.set_materials(table, [7; 6]); // 7 = 完全反射 on all faces
        let mut p = params3d_for(n, 3.0);
        p.inject_x = 32.0;
        p.inject_y = 32.0;
        p.inject_z = 32.0;
        p.inject_strength = 2.0;
        p.inject_radius = 3.0;
        sim.step(&p);
        p.inject_strength = 0.0;
        // In 3D the pulse is a thin expanding shell (sharp Huygens
        // propagation), so compare the peak |pressure| each probe
        // sees as the front passes, not an instantaneous value.
        let probes = [(42, 32, 32), (22, 32, 32), (32, 42, 32), (32, 32, 22)];
        let mut peaks = [0.0f32; 4];
        for _ in 0..80 {
            sim.step(&p);
            for (i, &(x, y, z)) in probes.iter().enumerate() {
                peaks[i] = peaks[i].max(sim.probe(x, y, z).abs());
            }
        }
        assert!(peaks[0] > 1e-3, "wave must reach the probes, peak = {}", peaks[0]);
        for (i, name) in ["x-", "y+", "z-"].iter().enumerate() {
            let rel = (peaks[0] - peaks[i + 1]).abs() / peaks[0];
            assert!(
                rel < 1e-4,
                "probe {name} peak = {} vs x+ = {} (rel diff {rel})",
                peaks[i + 1],
                peaks[0]
            );
        }
        assert!(sim.curr.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn acoustic3d_absorptive_faces_reduce_energy() {
        let n = 48u32;
        let run = |faces: [usize; 6]| -> f64 {
            let mut sim = CpuAcoustic3dSim::new(n);
            // Material 0 = reflective (0/0), 1 = flat alpha 0.9.
            sim.set_materials(vec![(0.0, 0.0), (0.9, 0.9)], faces);
            let mut p = params3d_for(n, 3.0);
            p.inject_x = 24.0;
            p.inject_y = 24.0;
            p.inject_z = 24.0;
            p.inject_strength = 2.0;
            p.inject_radius = 3.0;
            sim.step(&p);
            p.inject_strength = 0.0;
            for _ in 0..300 {
                sim.step(&p);
            }
            sim.energy()
        };
        let e_reflective = run([0; 6]);
        let e_absorptive = run([1; 6]);
        assert!(e_reflective > 0.0, "pulse must put energy into the field");
        assert!(
            e_absorptive < e_reflective,
            "absorptive faces ({e_absorptive}) must hold less energy than reflective ({e_reflective})"
        );
    }

    #[test]
    fn acoustic3d_slice_from_volume_pattern() {
        let n = 8u32;
        let mut sim = CpuAcoustic3dSim::new(n);
        let mut field = vec![0.0f32; (n * n * n) as usize];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    field[crate::acoustic::voxel_index(n, x, y, z)] =
                        x as f32 + 100.0 * y as f32 + 10000.0 * z as f32;
                }
            }
        }
        sim.set_curr(&field);
        let xy = sim.curr_slice(crate::acoustic::SlicePlane::Xy, 3);
        assert_eq!(xy.len(), 64);
        for v in 0..n {
            for u in 0..n {
                assert_eq!(
                    xy[(v * n + u) as usize],
                    u as f32 + 100.0 * v as f32 + 30000.0,
                    "XY slice mismatch at ({u}, {v})"
                );
            }
        }
        // Rendering the slice produces an n x n RGBA image.
        let mut rgba = Vec::new();
        sim.render_slice_rgba(crate::acoustic::SlicePlane::Xz, 2, &mut rgba);
        assert_eq!(rgba.len(), (n * n * 4) as usize);
    }

    #[test]
    fn boundary_rebuild_after_voxel_edit_updates_neighbour() {
        // v0.7: the precomputed boundary bytes must reflect a voxel
        // edit — the edited cell becomes a wall and its neighbours
        // gain that wall's material.
        let n = 16u32;
        let mut sim = CpuAcoustic3dSim::new(n);
        let centre = crate::acoustic::voxel_index(n, 8, 8, 8);
        let neighbour = crate::acoustic::voxel_index(n, 9, 8, 8);
        let far = crate::acoustic::voxel_index(n, 3, 3, 3);
        assert_eq!(sim.boundary_bytes()[centre], crate::acoustic::BOUNDARY_INTERIOR);
        assert_eq!(sim.boundary_bytes()[neighbour], crate::acoustic::BOUNDARY_INTERIOR);
        assert_eq!(sim.boundary_bytes()[far], crate::acoustic::BOUNDARY_INTERIOR);

        // Paint one wall voxel with material 4 (carpet) -> byte 5.
        let mut voxels = vec![0u8; (n * n * n) as usize];
        voxels[centre] = 5;
        sim.set_voxels(&voxels);
        assert_eq!(sim.boundary_bytes()[centre], crate::acoustic::BOUNDARY_WALL);
        assert_eq!(
            sim.boundary_bytes()[neighbour],
            crate::acoustic::boundary_byte_for_material(4),
            "neighbour must pick up the edited wall's material"
        );
        assert_eq!(
            crate::acoustic::boundary_byte_material(sim.boundary_bytes()[neighbour]),
            Some(4)
        );
        // A far interior voxel is untouched; an outer-face voxel
        // carries the face material (default face material 0).
        assert_eq!(sim.boundary_bytes()[far], crate::acoustic::BOUNDARY_INTERIOR);
        let face = crate::acoustic::voxel_index(n, 0, 8, 8);
        assert_eq!(
            sim.boundary_bytes()[face],
            crate::acoustic::boundary_byte_for_material(0)
        );

        // Changing the face materials rebuilds the face bytes too.
        let table: Vec<(f32, f32)> = crate::acoustic::material_presets()
            .iter()
            .map(|m| (m.alpha_low(), m.alpha_high()))
            .collect();
        sim.set_materials(table, [6, 0, 0, 0, 0, 0]);
        assert_eq!(
            sim.boundary_bytes()[face],
            crate::acoustic::boundary_byte_for_material(6)
        );
    }

    #[test]
    fn boundary_bytes_2d_classification() {
        let (w, h) = (8u32, 8u32);
        let mut obstacles = vec![0.0f32; (w * h) as usize];
        let mut map = vec![0u8; (w * h) as usize];
        obstacles[(4 * w + 4) as usize] = 1.0;
        map[(4 * w + 4) as usize] = 5; // absorber panel
        let bytes = crate::acoustic::boundary_bytes_2d(&obstacles, &map, 3, w, h);
        assert_eq!(bytes[(4 * w + 4) as usize], crate::acoustic::BOUNDARY_WALL);
        assert_eq!(
            bytes[(4 * w + 5) as usize],
            crate::acoustic::boundary_byte_for_material(5)
        );
        assert_eq!(bytes[(2 * w + 2) as usize], crate::acoustic::BOUNDARY_INTERIOR);
        assert_eq!(
            bytes[0],
            crate::acoustic::boundary_byte_for_material(3),
            "outer edge uses the outer material"
        );
    }
}
