//! Small wgpu helpers shared by the simulation modules.

use wgpu::util::DeviceExt;

pub fn storage_buffer(device: &wgpu::Device, label: &str, bytes: u64, extra_copy_src: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    if !extra_copy_src {
        usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage,
        mapped_at_creation: false,
    })
}

pub fn uniform_buffer<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, value: &T) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(value),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

pub fn compute_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

pub fn buf_entry(binding: u32, read_only: bool, uniform: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if uniform {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn storage_tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba8Unorm,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

pub fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader_source: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(shader_source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

pub fn bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[wgpu::BindGroupEntry],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries,
    })
}

pub fn buf_res(buffer: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
    buffer.as_entire_binding()
}

pub fn dispatch<'a>(pass: &mut wgpu::ComputePass<'a>, pipeline: &'a wgpu::ComputePipeline, bg: &'a wgpu::BindGroup, w: u32, h: u32) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
}

/// 2D dispatch for kernels with a custom @workgroup_size(wg_x, wg_y)
/// (the tiled acoustic stencil uses 16x16 since v0.7).
pub fn dispatch_wg<'a>(pass: &mut wgpu::ComputePass<'a>, pipeline: &'a wgpu::ComputePipeline, bg: &'a wgpu::BindGroup, w: u32, h: u32, wg_x: u32, wg_y: u32) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(w.div_ceil(wg_x).max(1), h.div_ceil(wg_y).max(1), 1);
}

/// 3D dispatch for @workgroup_size(wg.0, wg.1, wg.2) kernels
/// (the tiled 3D acoustic stencil uses 8x8x4 since v0.7).
pub fn dispatch_3d<'a>(pass: &mut wgpu::ComputePass<'a>, pipeline: &'a wgpu::ComputePipeline, bg: &'a wgpu::BindGroup, n: u32, wg: (u32, u32, u32)) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(
        n.div_ceil(wg.0).max(1),
        n.div_ceil(wg.1).max(1),
        n.div_ceil(wg.2).max(1),
    );
}

/// 1D dispatch for per-particle kernels (@workgroup_size(256)).
pub fn dispatch_1d<'a>(pass: &mut wgpu::ComputePass<'a>, pipeline: &'a wgpu::ComputePipeline, bg: &'a wgpu::BindGroup, count: u32) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(count.div_ceil(256).max(1), 1, 1);
}
