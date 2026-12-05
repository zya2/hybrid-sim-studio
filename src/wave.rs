//! Wave module: 2D wave equation on GPU compute.
//! Three field buffers rotate roles (curr / prev / next) each step.

use crate::gpu;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WaveParams {
    pub width: u32,
    pub height: u32,
    pub damping: f32,
    pub speed: f32,
    pub inject_x: f32,
    pub inject_y: f32,
    pub inject_strength: f32,
    pub inject_radius: f32,
    pub osc_value: f32,
    pub osc_x: f32,
    pub osc_y: f32,
    pub osc_radius: f32,
}

impl Default for WaveParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            damping: 0.996,
            speed: 0.45,
            inject_x: 0.0,
            inject_y: 0.0,
            inject_strength: 0.0,
            inject_radius: 6.0,
            osc_value: 0.0,
            osc_x: 0.0,
            osc_y: 0.0,
            osc_radius: 5.0,
        }
    }
}

pub struct WaveSim {
    pub width: u32,
    pub height: u32,
    fields: [wgpu::Buffer; 3],
    obstacle: wgpu::Buffer,
    uniform: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 3],
    /// (curr, prev, next) buffer indices for the *next* step.
    rotation: usize,
}

impl WaveSim {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, display_view: &wgpu::TextureView) -> Self {
        let n = (width * height) as u64;
        let fields = [
            gpu::storage_buffer(device, "wave field 0", n * 4, true),
            gpu::storage_buffer(device, "wave field 1", n * 4, true),
            gpu::storage_buffer(device, "wave field 2", n * 4, true),
        ];
        let obstacle = gpu::storage_buffer(device, "wave obstacle", n * 4, false);
        let mut params = WaveParams::default();
        params.width = width;
        params.height = height;
        let uniform = gpu::uniform_buffer(device, "wave params", &params);

        let layout = gpu::compute_layout(
            device,
            "wave layout",
            &[
                gpu::buf_entry(0, true, false),
                gpu::buf_entry(1, true, false),
                gpu::buf_entry(2, false, false),
                gpu::buf_entry(3, true, false),
                gpu::buf_entry(4, false, true),
                gpu::storage_tex_entry(5),
            ],
        );
        let pipeline = gpu::compute_pipeline(device, "wave step", include_str!("shaders/wave.wgsl"), &layout);

        // Rotations of (curr, prev, next): (0,1,2) -> (2,0,1) -> (1,2,0)
        let rotations: [(usize, usize, usize); 3] = [(0, 1, 2), (2, 0, 1), (1, 2, 0)];
        let bind_groups = rotations.map(|(c, p, nx)| {
            gpu::bind_group(
                device,
                "wave bg",
                &layout,
                &[
                    wgpu::BindGroupEntry { binding: 0, resource: gpu::buf_res(&fields[c]) },
                    wgpu::BindGroupEntry { binding: 1, resource: gpu::buf_res(&fields[p]) },
                    wgpu::BindGroupEntry { binding: 2, resource: gpu::buf_res(&fields[nx]) },
                    wgpu::BindGroupEntry { binding: 3, resource: gpu::buf_res(&obstacle) },
                    wgpu::BindGroupEntry { binding: 4, resource: gpu::buf_res(&uniform) },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(display_view),
                    },
                ],
            )
        });

        Self {
            width,
            height,
            fields,
            obstacle,
            uniform,
            pipeline,
            bind_groups,
            rotation: 0,
        }
    }

    pub fn upload_obstacles(&self, queue: &wgpu::Queue, data: &[f32]) {
        queue.write_buffer(&self.obstacle, 0, bytemuck::cast_slice(data));
    }

    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        for f in &self.fields {
            encoder.clear_buffer(f, 0, None);
        }
    }

    /// Buffer holding the current field (for probe readback).
    pub fn curr_buffer(&self) -> &wgpu::Buffer {
        let (c, _, _) = [(0usize, 1usize, 2usize), (2, 0, 1), (1, 2, 0)][self.rotation];
        &self.fields[c]
    }

    pub fn step(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, params: &WaveParams) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(params));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wave step"),
                timestamp_writes: None,
            });
            gpu::dispatch(&mut pass, &self.pipeline, &self.bind_groups[self.rotation], self.width, self.height);
        }
        self.rotation = (self.rotation + 1) % 3;
    }
}
