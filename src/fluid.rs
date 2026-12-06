//! Fluid module: stable-fluid smoke on GPU compute.
//! Semi-Lagrangian advection, divergence, pressure Jacobi (~20 iterations),
//! gradient subtraction. Velocity and dye ping-pong; pressure is cleared each
//! step and iterated an even number of times so it always ends in buffer 0.

use crate::gpu;

pub const PRESSURE_ITERATIONS: u32 = 20;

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
    pub _pad1: f32,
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
            _pad1: 0.0,
        }
    }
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

    splat_bgs: Vec<wgpu::BindGroup>,        // index = vel_cur (= dye_cur)
    advect_vel_bgs: Vec<wgpu::BindGroup>,   // index = vel_in
    advect_dye_bgs: Vec<wgpu::BindGroup>,   // index = dye_in (vel = other)
    divergence_bgs: Vec<wgpu::BindGroup>,   // index = vel
    pressure_bgs: Vec<wgpu::BindGroup>,     // index = pressure_in
    gradient_bgs: Vec<wgpu::BindGroup>,     // index = vel (pressure fixed 0)
    curl_bgs: Vec<wgpu::BindGroup>,         // index = vel
    vorticity_bgs: Vec<wgpu::BindGroup>,    // index = vel
    display_bgs: Vec<wgpu::BindGroup>,      // index = dye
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
        }

        Self {
            width,
            height,
            vel,
            dye,
            pressure,
            divergence,
            curl,
            obstacle,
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
            splat_bgs,
            advect_vel_bgs,
            advect_dye_bgs,
            divergence_bgs,
            pressure_bgs,
            gradient_bgs,
            curl_bgs,
            vorticity_bgs,
            display_bgs,
        }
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
        // 1. Splat (mouse force + dye) into current buffers.
        if params.splat_active != 0.0 {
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
        drop(pass);
    }
}
