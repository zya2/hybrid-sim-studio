//! Fluid module: stable-fluid smoke on GPU compute.
//! Semi-Lagrangian advection, divergence, pressure Jacobi (~20 iterations),
//! gradient subtraction. Velocity and dye ping-pong; pressure is cleared each
//! step and iterated an even number of times so it always ends in buffer 0.

use bytemuck::Zeroable;

use crate::gpu;

pub const PRESSURE_ITERATIONS: u32 = 20;

/// Capacity of the GPU particle buffer (the UI offers up to this).
pub const MAX_PARTICLES: u32 = 100_000;

/// Maximum number of fluid emitters (v0.7).
pub const MAX_EMITTERS: usize = 4;

/// Emitter velocity forcing gain: per step a cell receives
/// `dir * speed * fall * (dt * 60) * EMITTER_VEL_GAIN` velocity.
/// Shared verbatim by the WGSL splat shader and the CPU solver.
pub const EMITTER_VEL_GAIN: f32 = 0.05;
/// Emitter dye injection gain: per step a cell receives
/// `colour * dye_amount * fall * (dt * 60) * EMITTER_DYE_GAIN`
/// (0.9 matches the manual splat's dye strength at dt = 1/60).
pub const EMITTER_DYE_GAIN: f32 = 0.9;

/// One continuous fluid emitter (v0.7): a fixed jet source that
/// injects velocity and dye every step, unlike the manual mouse
/// splat. `angle_deg` is measured in screen space: 0 = east (+x),
/// 90 = south (+y, down-screen). In pulse mode the emitter is
/// only active during the `duty` fraction of each `period_s`
/// cycle (sim-time based).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Emitter {
    pub enabled: bool,
    /// Position in grid cells.
    pub x: f32,
    pub y: f32,
    pub angle_deg: f32,
    /// Jet speed in cells/s (forcing strength, see EMITTER_VEL_GAIN).
    pub speed: f32,
    /// Gaussian falloff radius in cells (same kernel as the splat).
    pub radius: f32,
    /// Dye injection amount multiplier.
    pub dye_amount: f32,
    pub color: [f32; 3],
    /// false = continuous, true = pulsed.
    pub pulse: bool,
    pub period_s: f32,
    pub duty: f32,
}

impl Emitter {
    /// Default emitter placed at (x, y) with the given dye colour.
    pub fn new(x: f32, y: f32, color: [f32; 3]) -> Self {
        Self {
            enabled: true,
            x,
            y,
            angle_deg: 0.0,
            speed: 80.0,
            radius: 6.0,
            dye_amount: 1.0,
            color,
            pulse: false,
            period_s: 1.0,
            duty: 0.5,
        }
    }

    /// Unit direction vector for `angle_deg` (screen space).
    pub fn dir(&self) -> (f32, f32) {
        let a = self.angle_deg.to_radians();
        (a.cos(), a.sin())
    }

    /// Whether the emitter injects at sim time `t` (seconds).
    /// Continuous emitters are always active; pulsed ones only
    /// during the duty fraction of the period. Duty 0 = never.
    /// The solvers evaluate the same test from the uniform form;
    /// this is the app-level statement of the rule (unit-tested).
    #[allow(dead_code)]
    pub fn is_active_at(&self, t: f32) -> bool {
        if !self.enabled {
            return false;
        }
        if !self.pulse {
            return true;
        }
        if self.period_s <= 0.0 {
            return true;
        }
        (t / self.period_s).fract() < self.duty
    }

    fn to_uniform(&self) -> EmitterUniform {
        let (dx, dy) = self.dir();
        EmitterUniform {
            pos_dir: [self.x, self.y, dx, dy],
            color: [self.color[0], self.color[1], self.color[2], self.dye_amount],
            misc: [self.radius, self.speed, self.period_s, self.duty],
            active: [
                if self.enabled { 1.0 } else { 0.0 },
                if self.pulse { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        }
    }
}

/// GPU uniform form of one emitter (4 vec4s = 64 bytes; the WGSL
/// `Emitter` struct in fluid_common.wgsl mirrors this layout).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EmitterUniform {
    /// x, y, dir_x, dir_y.
    pub pos_dir: [f32; 4],
    /// r, g, b, dye_amount.
    pub color: [f32; 4],
    /// radius, speed, period_s, duty.
    pub misc: [f32; 4],
    /// enabled (0/1), pulse mode (0/1), pad, pad.
    pub active: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FluidParams {
    pub width: u32,
    pub height: u32,
    pub dt: f32,
    pub vel_dissipation: f32,
    pub dye_dissipation: f32,
    pub splat_x: f32,
    pub splat_y: f32,
    pub splat_dx: f32,
    pub splat_dy: f32,
    pub splat_radius: f32,
    pub splat_active: f32,
    pub splat_r: f32,
    pub splat_g: f32,
    pub splat_b: f32,
    /// Vorticity confinement strength (0 = off). Used by the
    /// curl/vorticity passes (v0.3).
    pub vorticity_strength: f32,
    /// Active tracer particle count (0 = particles off, v0.5).
    pub particle_count: u32,
    /// Particle lifetime in seconds before respawn.
    pub particle_lifetime: f32,
    /// Step counter feeding the respawn hash.
    pub particle_frame: u32,
    /// 0 = white, 1 = colour by speed.
    pub particle_color_mode: u32,
    pub _pad2: f32,
    /// Fluid sim clock in seconds (drives emitter pulse phases, v0.7).
    pub emitter_sim_time: f32,
    pub _pad3: f32,
    pub _pad4: f32,
    pub _pad5: f32,
    /// Emitter uniform array (v0.7); disabled slots have
    /// active[0] = 0 and are skipped by the shader.
    pub emitters: [EmitterUniform; MAX_EMITTERS],
}

impl FluidParams {
    /// Fill the emitter uniform array from the app-level emitters.
    pub fn set_emitters(&mut self, emitters: &[Emitter]) {
        self.emitters = [EmitterUniform::zeroed(); MAX_EMITTERS];
        for (i, e) in emitters.iter().take(MAX_EMITTERS).enumerate() {
            self.emitters[i] = e.to_uniform();
        }
    }

    /// True when at least one emitter slot is enabled (the splat
    /// pass must run even without a manual mouse splat).
    pub fn any_emitter_enabled(&self) -> bool {
        self.emitters.iter().any(|e| e.active[0] != 0.0)
    }
}

impl Default for FluidParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            dt: 0.016,
            vel_dissipation: 0.999,
            dye_dissipation: 0.995,
            splat_x: 0.0,
            splat_y: 0.0,
            splat_dx: 0.0,
            splat_dy: 0.0,
            splat_radius: 10.0,
            splat_active: 0.0,
            splat_r: 0.3,
            splat_g: 0.6,
            splat_b: 1.0,
            vorticity_strength: 0.0,
            particle_count: 0,
            particle_lifetime: 4.0,
            particle_frame: 0,
            particle_color_mode: 1,
            _pad2: 0.0,
            emitter_sim_time: 0.0,
            _pad3: 0.0,
            _pad4: 0.0,
            _pad5: 0.0,
            emitters: [EmitterUniform::zeroed(); MAX_EMITTERS],
        }
    }
}

/// Initial particle positions (hash-random, staggered ages) —
/// same hash as the respawn logic so CPU/GPU start alike.
fn initial_particles(width: u32, height: u32) -> Vec<[f32; 4]> {
    fn hash01(seed: u32, salt: u32) -> f32 {
        let mut h = seed
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(salt.wrapping_mul(0x27D4_EB2F));
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        (h >> 8) as f32 / (1u32 << 24) as f32
    }
    (0..MAX_PARTICLES)
        .map(|i| {
            [
                hash01(i, 0) * width as f32,
                hash01(i, 1) * height as f32,
                hash01(i, 2) * 2.0,
                0.0,
            ]
        })
        .collect()
}

const COMMON: &str = include_str!("shaders/fluid_common.wgsl");

fn shader(body: &str) -> String {
    format!("{COMMON}\n{body}")
}

pub struct FluidSim {
    pub width: u32,
    pub height: u32,
    vel: [wgpu::Buffer; 2],
    dye: [wgpu::Buffer; 2],
    pressure: [wgpu::Buffer; 2],
    divergence: wgpu::Buffer,
    curl: wgpu::Buffer,
    obstacle: wgpu::Buffer,
    /// Tracer particles: vec4(x, y, age, speed), MAX_PARTICLES.
    particles: wgpu::Buffer,
    uniform: wgpu::Buffer,
    vel_cur: usize,
    dye_cur: usize,

    splat_pipeline: wgpu::ComputePipeline,
    advect_vel_pipeline: wgpu::ComputePipeline,
    advect_dye_pipeline: wgpu::ComputePipeline,
    divergence_pipeline: wgpu::ComputePipeline,
    pressure_pipeline: wgpu::ComputePipeline,
    gradient_pipeline: wgpu::ComputePipeline,
    curl_pipeline: wgpu::ComputePipeline,
    vorticity_pipeline: wgpu::ComputePipeline,
    display_pipeline: wgpu::ComputePipeline,
    particle_advect_pipeline: wgpu::ComputePipeline,
    particle_draw_pipeline: wgpu::ComputePipeline,

    splat_bgs: Vec<wgpu::BindGroup>,        // index = vel_cur (= dye_cur)
    advect_vel_bgs: Vec<wgpu::BindGroup>,   // index = vel_in
    advect_dye_bgs: Vec<wgpu::BindGroup>,   // index = dye_in (vel = other)
    divergence_bgs: Vec<wgpu::BindGroup>,   // index = vel
    pressure_bgs: Vec<wgpu::BindGroup>,     // index = pressure_in
    gradient_bgs: Vec<wgpu::BindGroup>,     // index = vel (pressure fixed 0)
    curl_bgs: Vec<wgpu::BindGroup>,         // index = vel
    vorticity_bgs: Vec<wgpu::BindGroup>,    // index = vel
    display_bgs: Vec<wgpu::BindGroup>,      // index = dye
    particle_advect_bgs: Vec<wgpu::BindGroup>, // index = vel
    particle_draw_bg: wgpu::BindGroup,
}

impl FluidSim {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, display_view: &wgpu::TextureView) -> Self {
        let n = (width * height) as u64;
        let vel = [
            gpu::storage_buffer(device, "fluid vel 0", n * 8, false),
            gpu::storage_buffer(device, "fluid vel 1", n * 8, false),
        ];
        let dye = [
            gpu::storage_buffer(device, "fluid dye 0", n * 16, false),
            gpu::storage_buffer(device, "fluid dye 1", n * 16, false),
        ];
        let pressure = [
            gpu::storage_buffer(device, "fluid pressure 0", n * 4, false),
            gpu::storage_buffer(device, "fluid pressure 1", n * 4, false),
        ];
        let divergence = gpu::storage_buffer(device, "fluid divergence", n * 4, false);
        let curl = gpu::storage_buffer(device, "fluid curl", n * 4, false);
        let obstacle = gpu::storage_buffer(device, "fluid obstacle", n * 4, false);
        let particles = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fluid particles"),
                contents: bytemuck::cast_slice(&initial_particles(width, height)),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let mut params = FluidParams::default();
        params.width = width;
        params.height = height;
        let uniform = gpu::uniform_buffer(device, "fluid params", &params);
        let u = &uniform;

        // --- layouts + pipelines ---
        let splat_layout = gpu::compute_layout(device, "splat layout", &[
            gpu::buf_entry(0, false, false), gpu::buf_entry(1, false, false), gpu::buf_entry(2, false, true),
        ]);
        let splat_pipeline = gpu::compute_pipeline(device, "splat", &shader(include_str!("shaders/fluid_splat.wgsl")), &splat_layout);

        let advect_vel_layout = gpu::compute_layout(device, "advect vel layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, false, false), gpu::buf_entry(2, false, true),
        ]);
        let advect_vel_pipeline = gpu::compute_pipeline(device, "advect vel", &shader(include_str!("shaders/fluid_advect_vel.wgsl")), &advect_vel_layout);

        let advect_dye_layout = gpu::compute_layout(device, "advect dye layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, true, false),
            gpu::buf_entry(2, false, false), gpu::buf_entry(3, false, true),
        ]);
        let advect_dye_pipeline = gpu::compute_pipeline(device, "advect dye", &shader(include_str!("shaders/fluid_advect_dye.wgsl")), &advect_dye_layout);

        let divergence_layout = gpu::compute_layout(device, "divergence layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, false, false),
            gpu::buf_entry(2, true, false), gpu::buf_entry(3, false, true),
        ]);
        let divergence_pipeline = gpu::compute_pipeline(device, "divergence", &shader(include_str!("shaders/fluid_divergence.wgsl")), &divergence_layout);

        let pressure_layout = gpu::compute_layout(device, "pressure layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, true, false),
            gpu::buf_entry(2, false, false), gpu::buf_entry(3, false, true),
        ]);
        let pressure_pipeline = gpu::compute_pipeline(device, "pressure", &shader(include_str!("shaders/fluid_pressure.wgsl")), &pressure_layout);

        let gradient_layout = gpu::compute_layout(device, "gradient layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, false, false),
            gpu::buf_entry(2, true, false), gpu::buf_entry(3, false, true),
        ]);
        let gradient_pipeline = gpu::compute_pipeline(device, "gradient", &shader(include_str!("shaders/fluid_gradient.wgsl")), &gradient_layout);

        let curl_layout = gpu::compute_layout(device, "curl layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, false, false), gpu::buf_entry(2, false, true),
        ]);
        let curl_pipeline = gpu::compute_pipeline(device, "curl", &shader(include_str!("shaders/fluid_curl.wgsl")), &curl_layout);

        let vorticity_layout = gpu::compute_layout(device, "vorticity layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, false, false),
            gpu::buf_entry(2, true, false), gpu::buf_entry(3, false, true),
        ]);
        let vorticity_pipeline = gpu::compute_pipeline(device, "vorticity", &shader(include_str!("shaders/fluid_vorticity.wgsl")), &vorticity_layout);

        let display_layout = gpu::compute_layout(device, "fluid display layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, true, false),
            gpu::buf_entry(2, false, true), gpu::storage_tex_entry(3),
        ]);
        let display_pipeline = gpu::compute_pipeline(device, "fluid display", &shader(include_str!("shaders/fluid_display.wgsl")), &display_layout);

        let particle_advect_layout = gpu::compute_layout(device, "particle advect layout", &[
            gpu::buf_entry(0, true, false), gpu::buf_entry(1, false, false),
            gpu::buf_entry(2, true, false), gpu::buf_entry(3, false, true),
        ]);
        let particle_advect_pipeline = gpu::compute_pipeline(device, "particle advect", &shader(include_str!("shaders/fluid_particles.wgsl")), &particle_advect_layout);

        let particle_draw_layout = gpu::compute_layout(device, "particle draw layout", &[
            gpu::buf_entry(0, true, false), gpu::storage_tex_entry(1), gpu::buf_entry(2, false, true),
        ]);
        let particle_draw_pipeline = gpu::compute_pipeline(device, "particle draw", &shader(include_str!("shaders/fluid_particle_draw.wgsl")), &particle_draw_layout);

        // --- bind groups ---
        fn entry<'a>(binding: u32, b: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
            wgpu::BindGroupEntry {
                binding,
                resource: gpu::buf_res(b),
            }
        }
        let mut splat_bgs = Vec::new();
        let mut advect_vel_bgs = Vec::new();
        let mut advect_dye_bgs = Vec::new();
        let mut divergence_bgs = Vec::new();
        let mut pressure_bgs = Vec::new();
        let mut gradient_bgs = Vec::new();
        let mut curl_bgs = Vec::new();
        let mut vorticity_bgs = Vec::new();
        let mut display_bgs = Vec::new();
        let mut particle_advect_bgs = Vec::new();
        for i in 0..2 {
            let o = 1 - i;
            splat_bgs.push(gpu::bind_group(device, "splat bg", &splat_layout, &[
                entry(0, &vel[i]), entry(1, &dye[i]), entry(2, u),
            ]));
            advect_vel_bgs.push(gpu::bind_group(device, "advect vel bg", &advect_vel_layout, &[
                entry(0, &vel[i]), entry(1, &vel[o]), entry(2, u),
            ]));
            // Dye advection runs after velocity advection, when vel index is `o`.
            advect_dye_bgs.push(gpu::bind_group(device, "advect dye bg", &advect_dye_layout, &[
                entry(0, &dye[i]), entry(1, &vel[o]), entry(2, &dye[o]), entry(3, u),
            ]));
            divergence_bgs.push(gpu::bind_group(device, "divergence bg", &divergence_layout, &[
                entry(0, &vel[i]), entry(1, &divergence), entry(2, &obstacle), entry(3, u),
            ]));
            pressure_bgs.push(gpu::bind_group(device, "pressure bg", &pressure_layout, &[
                entry(0, &pressure[i]), entry(1, &divergence), entry(2, &pressure[o]), entry(3, u),
            ]));
            gradient_bgs.push(gpu::bind_group(device, "gradient bg", &gradient_layout, &[
                entry(0, &pressure[0]), entry(1, &vel[i]), entry(2, &obstacle), entry(3, u),
            ]));
            curl_bgs.push(gpu::bind_group(device, "curl bg", &curl_layout, &[
                entry(0, &vel[i]), entry(1, &curl), entry(2, u),
            ]));
            vorticity_bgs.push(gpu::bind_group(device, "vorticity bg", &vorticity_layout, &[
                entry(0, &curl), entry(1, &vel[i]), entry(2, &obstacle), entry(3, u),
            ]));
            display_bgs.push(gpu::bind_group(device, "fluid display bg", &display_layout, &[
                entry(0, &dye[i]), entry(1, &obstacle), entry(2, u),
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(display_view) },
            ]));
            particle_advect_bgs.push(gpu::bind_group(device, "particle advect bg", &particle_advect_layout, &[
                entry(0, &vel[i]), entry(1, &particles), entry(2, &obstacle), entry(3, u),
            ]));
        }
        let particle_draw_bg = gpu::bind_group(device, "particle draw bg", &particle_draw_layout, &[
            entry(0, &particles),
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(display_view) },
            entry(2, u),
        ]);

        Self {
            width,
            height,
            vel,
            dye,
            pressure,
            divergence,
            curl,
            obstacle,
            particles,
            uniform,
            vel_cur: 0,
            dye_cur: 0,
            splat_pipeline,
            advect_vel_pipeline,
            advect_dye_pipeline,
            divergence_pipeline,
            pressure_pipeline,
            gradient_pipeline,
            curl_pipeline,
            vorticity_pipeline,
            display_pipeline,
            particle_advect_pipeline,
            particle_draw_pipeline,
            splat_bgs,
            advect_vel_bgs,
            advect_dye_bgs,
            divergence_bgs,
            pressure_bgs,
            gradient_bgs,
            curl_bgs,
            vorticity_bgs,
            display_bgs,
            particle_advect_bgs,
            particle_draw_bg,
        }
    }

    /// Re-seed all particles at hash-random positions (used when
    /// the particle count changes or particles are re-enabled).
    pub fn reset_particles(&self, queue: &wgpu::Queue) {
        queue.write_buffer(
            &self.particles,
            0,
            bytemuck::cast_slice(&initial_particles(self.width, self.height)),
        );
    }

    pub fn upload_obstacles(&self, queue: &wgpu::Queue, data: &[f32]) {
        queue.write_buffer(&self.obstacle, 0, bytemuck::cast_slice(data));
    }

    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        for b in self.vel.iter().chain(self.dye.iter()).chain(self.pressure.iter()) {
            encoder.clear_buffer(b, 0, None);
        }
        encoder.clear_buffer(&self.divergence, 0, None);
        encoder.clear_buffer(&self.curl, 0, None);
    }

    /// One fluid step. `pressure_iterations` is the Jacobi iteration
    /// count and MUST be even (20/40/80 in the UI) so the pressure
    /// result returns to pressure[0] for the gradient pass.
    pub fn step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &FluidParams,
        pressure_iterations: u32,
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(params));
        let (w, h) = (self.width, self.height);

        encoder.clear_buffer(&self.pressure[0], 0, None);
        encoder.clear_buffer(&self.pressure[1], 0, None);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fluid step"),
            timestamp_writes: None,
        });
        // 1. Splat (mouse force + dye) and emitters (v0.7) into
        // current buffers. The pass runs when either is active.
        if params.splat_active != 0.0 || params.any_emitter_enabled() {
            gpu::dispatch(&mut pass, &self.splat_pipeline, &self.splat_bgs[self.vel_cur], w, h);
        }
        // 2. Advect velocity (ping-pong).
        gpu::dispatch(&mut pass, &self.advect_vel_pipeline, &self.advect_vel_bgs[self.vel_cur], w, h);
        self.vel_cur = 1 - self.vel_cur;
        // 3. Advect dye using the new velocity.
        gpu::dispatch(&mut pass, &self.advect_dye_pipeline, &self.advect_dye_bgs[self.dye_cur], w, h);
        self.dye_cur = 1 - self.dye_cur;
        // 4. Divergence.
        gpu::dispatch(&mut pass, &self.divergence_pipeline, &self.divergence_bgs[self.vel_cur], w, h);
        // 5. Pressure Jacobi (even count -> result returns to pressure[0]).
        let mut p_cur = 0usize;
        for _ in 0..pressure_iterations {
            gpu::dispatch(&mut pass, &self.pressure_pipeline, &self.pressure_bgs[p_cur], w, h);
            p_cur = 1 - p_cur;
        }
        // 6. Gradient subtraction.
        gpu::dispatch(&mut pass, &self.gradient_pipeline, &self.gradient_bgs[self.vel_cur], w, h);
        // 7. Vorticity confinement (optional, v0.3): curl, then the
        // confinement force back into the velocity.
        if params.vorticity_strength != 0.0 {
            gpu::dispatch(&mut pass, &self.curl_pipeline, &self.curl_bgs[self.vel_cur], w, h);
            gpu::dispatch(&mut pass, &self.vorticity_pipeline, &self.vorticity_bgs[self.vel_cur], w, h);
        }
        // 8. Write display texture from dye.
        gpu::dispatch(&mut pass, &self.display_pipeline, &self.display_bgs[self.dye_cur], w, h);
        // 9. Tracer particles (v0.5): advect through the final
        // velocity field, then scatter onto the display texture.
        if params.particle_count > 0 {
            let count = params.particle_count.min(MAX_PARTICLES);
            gpu::dispatch_1d(&mut pass, &self.particle_advect_pipeline, &self.particle_advect_bgs[self.vel_cur], count);
            gpu::dispatch_1d(&mut pass, &self.particle_draw_pipeline, &self.particle_draw_bg, count);
        }
        drop(pass);
    }
}
