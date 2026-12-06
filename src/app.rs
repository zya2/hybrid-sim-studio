//! Application shell: winit window + egui panel + wgpu surface.
//! CPU side (hybrid division): UI, obstacle rasterisation bookkeeping,
//! FPS/step statistics, probe readback handling and graph history.
//! GPU side: all simulation math (see wave.rs / fluid.rs).

use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Instant;

use crate::acoustic::{
    acoustic_grid_params, estimate_rt60, response_graph_points, AcousticParams, AcousticSim,
    HistoryBuffer, HISTORY_CAP,
};
use crate::cpu::{CpuAcousticSim, CpuFluidSim, CpuWaveSim};
use crate::fluid::{FluidParams, FluidSim};
use crate::wave::{WaveParams, WaveSim};

pub const PANEL_WIDTH_POINTS: f32 = 280.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Module {
    Wave,
    Fluid,
    Acoustic,
}

/// Acoustic source mode (v0.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AcousticSource {
    Pulse,
    Sine,
}

/// User-selected compute preference (egui panel, in-session only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ComputeMode {
    Auto,
    Gpu,
    Cpu,
}

/// Backend actually running the simulation right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Gpu,
    Cpu,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Brush {
    Inject,
    Obstacle,
    Erase,
    Probe,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewParams {
    panel_px: f32,
    window_w: f32,
    window_h: f32,
    _pad: f32,
}

struct App {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    adapter_name: String,
    /// True when wgpu only found a software (CPU/WARP) adapter.
    software_adapter: bool,
    mode: ComputeMode,
    backend: Backend,
    cpu_wave: CpuWaveSim,
    cpu_fluid: CpuFluidSim,
    cpu_acoustic: CpuAcousticSim,
    cpu_rgba: Vec<u8>,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    render_pipeline: wgpu::RenderPipeline,
    render_bind_group: wgpu::BindGroup,
    view_uniform: wgpu::Buffer,
    #[allow(dead_code)]
    display_texture: wgpu::Texture,

    grid: u32,
    /// GPU sims are created lazily / fault-isolated (see create_gpu_sims):
    /// a GPU sim that fails validation becomes None and its module falls
    /// back to the CPU solver instead of killing the whole app.
    wave: Option<WaveSim>,
    fluid: Option<FluidSim>,
    acoustic: Option<AcousticSim>,
    /// Why GPU sim creation failed, if it did. Shown in red in the panel;
    /// CPU mode remains available whenever this is set.
    gpu_error: Option<String>,
    obstacles: Vec<f32>,
    obstacles_dirty: bool,

    module: Module,
    brush: Brush,
    playing: bool,
    single_step: bool,
    reset_requested: bool,

    wave_damping: f32,
    wave_speed: f32,
    oscillator: bool,
    osc_freq: f32,
    osc_phase: f32,
    source_pos: (f32, f32),

    dye_dissipation: f32,
    vel_dissipation: f32,
    splat_radius: f32,
    brush_radius: f32,
    splat_hue: f32,

    // Quality controls (v0.3 Part A)
    wave_substeps: u32,
    fluid_substeps: u32,
    fluid_jacobi: u32,
    vorticity_on: bool,
    vorticity_strength: f32,

    // Acoustic controls + state (v0.3 Part B)
    room_width_m: f32,
    absorption: f32,
    acoustic_source: AcousticSource,
    sine_freq_hz: f32,
    step_budget: u32,
    acoustic_history: HistoryBuffer,
    acoustic_steps: u64,
    acoustic_sim_time: f64,
    acoustic_real_time: f64,
    pulse_pending: bool,
    prev_mouse_down: bool,
    freq_points: Vec<(f32, f32)>,
    rt60_result: Option<f32>,
    analysis_done: bool,

    mouse_pos: (f64, f64),
    mouse_down: bool,
    prev_grid_pos: Option<(f32, f32)>,

    probe_pos: (u32, u32),
    probe_value: f32,
    probe_history: Vec<f32>,
    probe_staging: wgpu::Buffer,
    probe_pending: Option<Receiver<()>>,
    frame_index: u64,

    last_frame: Instant,
    fps_ema: f32,
    step_ms_ema: f32,
    first_frame_logged: bool,
}

impl App {
    async fn new(window: Arc<winit::window::Window>) -> Self {
        crate::log::log("App::new: start");
        let size = window.inner_size();
        crate::log::log(&format!(
            "window created: inner size {}x{} (physical px)",
            size.width, size.height
        ));
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .expect("create surface");
        crate::log::log("surface created");

        // ---- Enumerate every adapter first (diagnostics + fallback pool).
        // On a machine like a Surface Laptop 5 (Iris Xe only) the same GPU
        // shows up under several backends (Dx12 / Vulkan / Gl); if device
        // creation fails on one, the next enumerated adapter may work.
        let enumerated = instance.enumerate_adapters(wgpu::Backends::all());
        crate::log::log(&format!(
            "enumerate_adapters: {} adapter(s)",
            enumerated.len()
        ));
        for (i, a) in enumerated.iter().enumerate() {
            let info = a.get_info();
            crate::log::log(&format!(
                "adapter[{i}]: name={:?} device_type={:?} backend={:?} driver={:?} driver_info={:?}",
                info.name, info.device_type, info.backend, info.driver, info.driver_info
            ));
        }

        // Candidate order: the surface-compatible HighPerformance adapter
        // first (original behaviour), then a software (WARP) fallback
        // adapter if no real GPU answered, then every enumerated adapter.
        let mut candidates: Vec<wgpu::Adapter> = Vec::new();
        let mut candidate_keys: Vec<String> = Vec::new();
        let primary = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await;
        let primary_found = primary.is_some();
        match primary {
            Some(a) => {
                let info = a.get_info();
                crate::log::log(&format!(
                    "request_adapter(HighPerformance): name={:?} device_type={:?} backend={:?}",
                    info.name, info.device_type, info.backend
                ));
                add_candidate(&mut candidates, &mut candidate_keys, a);
            }
            None => crate::log::log("request_adapter(HighPerformance): no adapter"),
        }
        if !primary_found {
            // No real GPU: ask for a software adapter (e.g. WARP on Windows)
            // so the window and egui can still render while the simulation
            // runs on the CPU solvers.
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::None,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: true,
                })
                .await
            {
                Some(a) => {
                    let info = a.get_info();
                    crate::log::log(&format!(
                        "request_adapter(force_fallback): name={:?} device_type={:?} backend={:?}",
                        info.name, info.device_type, info.backend
                    ));
                    add_candidate(&mut candidates, &mut candidate_keys, a);
                }
                None => crate::log::log("request_adapter(force_fallback): no adapter"),
            }
        }
        for a in enumerated {
            add_candidate(&mut candidates, &mut candidate_keys, a);
        }
        crate::log::log(&format!(
            "device candidates: {} unique adapter(s)",
            candidates.len()
        ));

        // ---- Try request_device on each candidate in turn. Only give up
        // after ALL adapters fail (previously the first failure panicked).
        let mut chosen: Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> = None;
        for (i, adapter) in candidates.into_iter().enumerate() {
            let info = adapter.get_info();
            crate::log::log(&format!(
                "request_device attempt {i}: name={:?} device_type={:?} backend={:?}",
                info.name, info.device_type, info.backend
            ));
            // Downlevel limits are the conservative set this app actually
            // needs; Limits::default() asks for more than some integrated
            // GPUs / software adapters grant.
            let required_limits =
                wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
            match adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("hybrid-sim device"),
                        required_features: wgpu::Features::empty(),
                        required_limits,
                    },
                    None,
                )
                .await
            {
                Ok((device, queue)) => {
                    crate::log::log(&format!(
                        "device created on adapter {i}: features={:?} limits.max_buffer_size={} limits.max_storage_buffer_binding_size={} limits.max_compute_workgroups_per_dimension={}",
                        device.features(),
                        device.limits().max_buffer_size,
                        device.limits().max_storage_buffer_binding_size,
                        device.limits().max_compute_workgroups_per_dimension,
                    ));
                    chosen = Some((adapter, device, queue));
                    break;
                }
                Err(e) => {
                    crate::log::log(&format!(
                        "request_device attempt {i} FAILED: {e} — trying next adapter"
                    ));
                }
            }
        }
        let (adapter, device, queue) = chosen.expect(
            "no usable adapter: request_device failed on every enumerated adapter \
             (see hybrid-sim-studio.log next to the exe for details)",
        );
        device.on_uncaptured_error(Box::new(|err| {
            crate::log::log(&format!("wgpu uncaptured error: {err}"));
        }));

        let adapter_info = adapter.get_info();
        let adapter_name = adapter_info.name.clone();
        let software_adapter = adapter_info.device_type == wgpu::DeviceType::Cpu;
        crate::log::log(&format!(
            "chosen adapter: name={:?} device_type={:?} backend={:?} software={}",
            adapter_info.name, adapter_info.device_type, adapter_info.backend, software_adapter
        ));

        // ---- Surface capabilities: log before indexing anything, and
        // guard against empty lists instead of panicking on [0].
        let caps = surface.get_capabilities(&adapter);
        crate::log::log(&format!(
            "surface capabilities: {} format(s) {:?}, {} alpha_mode(s) {:?}, {} present_mode(s) {:?}",
            caps.formats.len(),
            caps.formats,
            caps.alpha_modes.len(),
            caps.alpha_modes,
            caps.present_modes.len(),
            caps.present_modes,
        ));
        if caps.formats.is_empty() {
            crate::log::log("FATAL: surface reports no formats");
        }
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .expect("surface reports no formats (see hybrid-sim-studio.log)");
        let alpha_mode = caps.alpha_modes.first().copied().unwrap_or_else(|| {
            crate::log::log("surface reports no alpha modes; using Opaque");
            wgpu::CompositeAlphaMode::Opaque
        });
        crate::log::log(&format!(
            "surface format chosen: {format:?}, alpha_mode: {alpha_mode:?}"
        ));
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        crate::log::log("surface configured");

        // egui setup
        let egui_ctx = egui::Context::default();
        install_japanese_font(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui_ctx.viewport_id(),
            &window,
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1);
        crate::log::log("egui renderer created");

        // Display texture + CPU sims (always available).
        let grid = 256u32;
        let display_texture = create_display_texture(&device, grid);
        let display_view = display_texture.create_view(&Default::default());
        let cpu_wave = CpuWaveSim::new(grid, grid);
        let cpu_fluid = CpuFluidSim::new(grid, grid);
        let cpu_acoustic = CpuAcousticSim::new(grid, grid);
        crate::log::log("CPU sims created");

        // GPU sims are fault-isolated: if the initial backend is CPU
        // (software adapter), skip GPU sim creation entirely — it is done
        // lazily on the first switch to GPU/Auto. If GPU sim creation
        // fails validation, log it, remember the error for the panel, and
        // continue with the CPU solvers instead of crashing.
        let mut backend = if software_adapter {
            Backend::Cpu
        } else {
            Backend::Gpu
        };
        let mut wave: Option<WaveSim> = None;
        let mut fluid: Option<FluidSim> = None;
        let mut acoustic: Option<AcousticSim> = None;
        let mut gpu_error: Option<String> = None;
        if backend == Backend::Gpu {
            crate::log::log("GPU sim creation start (Wave)");
            crate::log::log("GPU sim creation start (Fluid)");
            crate::log::log("GPU sim creation start (Acoustic)");
            let sims = create_gpu_sims(&device, grid, &display_view).await;
            wave = sims.wave;
            fluid = sims.fluid;
            acoustic = sims.acoustic;
            gpu_error = sims.error;
            crate::log::log(&format!(
                "GPU sim creation done: wave={} fluid={} acoustic={} error={:?}",
                wave.is_some(),
                fluid.is_some(),
                acoustic.is_some(),
                gpu_error
            ));
            if wave.is_none() && fluid.is_none() && acoustic.is_none() && gpu_error.is_some() {
                backend = Backend::Cpu;
                crate::log::log("GPU sims unavailable; falling back to CPU backend");
            }
        } else {
            crate::log::log("GPU sim creation skipped (initial backend is CPU)");
        }
        crate::log::log(&format!(
            "backend mode decided: mode=Auto backend={backend:?}"
        ));

        // Fullscreen render pipeline sampling the display texture
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sim sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view_uniform = crate::gpu::uniform_buffer(
            &device,
            "view params",
            &ViewParams {
                panel_px: PANEL_WIDTH_POINTS,
                window_w: config.width as f32,
                window_h: config.height as f32,
                _pad: 0.0,
            },
        );
        let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render bg"),
            layout: &render_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&display_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: view_uniform.as_entire_binding(),
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/display.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render layout"),
            bind_group_layouts: &[&render_layout],
            push_constant_ranges: &[],
        });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });

        let probe_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            surface,
            config,
            adapter_name,
            software_adapter,
            mode: ComputeMode::Auto,
            backend,
            cpu_wave,
            cpu_fluid,
            cpu_acoustic,
            cpu_rgba: Vec::new(),
            egui_ctx,
            egui_state,
            egui_renderer,
            render_pipeline,
            render_bind_group,
            view_uniform,
            display_texture,
            grid,
            wave,
            fluid,
            acoustic,
            gpu_error,
            obstacles: vec![0.0; (grid * grid) as usize],
            obstacles_dirty: true,
            module: Module::Wave,
            brush: Brush::Inject,
            playing: true,
            single_step: false,
            reset_requested: false,
            wave_damping: 0.996,
            wave_speed: 0.45,
            oscillator: false,
            osc_freq: 1.0,
            osc_phase: 0.0,
            source_pos: (64.0, 128.0),
            dye_dissipation: 0.995,
            vel_dissipation: 0.999,
            splat_radius: 10.0,
            brush_radius: 6.0,
            splat_hue: 0.55,
            wave_substeps: 1,
            fluid_substeps: 1,
            fluid_jacobi: crate::fluid::PRESSURE_ITERATIONS,
            vorticity_on: false,
            vorticity_strength: 2.0,
            room_width_m: 5.0,
            absorption: 0.2,
            acoustic_source: AcousticSource::Pulse,
            sine_freq_hz: 440.0,
            step_budget: 50,
            acoustic_history: HistoryBuffer::new(HISTORY_CAP),
            acoustic_steps: 0,
            acoustic_sim_time: 0.0,
            acoustic_real_time: 0.0,
            pulse_pending: false,
            prev_mouse_down: false,
            freq_points: Vec::new(),
            rt60_result: None,
            analysis_done: false,
            mouse_pos: (0.0, 0.0),
            mouse_down: false,
            prev_grid_pos: None,
            probe_pos: (128, 128),
            probe_value: 0.0,
            probe_history: Vec::new(),
            probe_staging,
            probe_pending: None,
            frame_index: 0,
            last_frame: Instant::now(),
            fps_ema: 0.0,
            step_ms_ema: 0.0,
            first_frame_logged: false,
        }
    }

    fn rebuild_grid(&mut self, grid: u32) {
        self.grid = grid;
        self.display_texture = create_display_texture(&self.device, grid);
        let view = self.display_texture.create_view(&Default::default());
        // GPU sims are only recreated when the GPU backend is active; in
        // CPU mode they are created lazily on the first switch to GPU.
        self.wave = None;
        self.fluid = None;
        self.acoustic = None;
        if self.backend == Backend::Gpu {
            crate::log::log(&format!("rebuild_grid {grid}: GPU sim creation start"));
            let sims = create_gpu_sims_blocking(&self.device, grid, &view);
            self.wave = sims.wave;
            self.fluid = sims.fluid;
            self.acoustic = sims.acoustic;
            crate::log::log(&format!(
                "rebuild_grid {grid}: GPU sim creation done: wave={} fluid={} acoustic={} error={:?}",
                self.wave.is_some(),
                self.fluid.is_some(),
                self.acoustic.is_some(),
                sims.error
            ));
            if sims.error.is_some() {
                self.gpu_error = sims.error;
                if !self.gpu_sims_any() {
                    self.backend = Backend::Cpu;
                    crate::log::log("rebuild_grid: GPU sims unavailable; falling back to CPU backend");
                }
            } else {
                self.gpu_error = None;
            }
        }
        self.cpu_wave = CpuWaveSim::new(grid, grid);
        self.cpu_fluid = CpuFluidSim::new(grid, grid);
        self.cpu_acoustic = CpuAcousticSim::new(grid, grid);
        self.reset_acoustic_state();
        self.cpu_rgba = Vec::new();
        self.obstacles = vec![0.0; (grid * grid) as usize];
        self.obstacles_dirty = true;
        self.probe_pos = (grid / 2, grid / 2);
        self.source_pos = (grid as f32 * 0.25, grid as f32 * 0.5);
        self.probe_history.clear();
        // Rebuild render bind group against the new display texture.
        // (Sampler and uniform are re-created identically to App::new.)
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sim sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let layout = self.render_pipeline.get_bind_group_layout(0);
        self.render_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.view_uniform.as_entire_binding(),
                },
            ],
        });
    }

    fn gpu_sims_any(&self) -> bool {
        self.wave.is_some() || self.fluid.is_some() || self.acoustic.is_some()
    }

    /// Clear all acoustic run state (history, clocks, analysis).
    fn reset_acoustic_state(&mut self) {
        self.acoustic_history.clear();
        self.acoustic_steps = 0;
        self.acoustic_sim_time = 0.0;
        self.acoustic_real_time = 0.0;
        self.pulse_pending = false;
        self.freq_points.clear();
        self.rt60_result = None;
        self.analysis_done = false;
    }

    /// Physical grid parameters for the current acoustic settings.
    fn acoustic_grid(&self) -> crate::acoustic::AcousticGrid {
        acoustic_grid_params(self.room_width_m, self.grid)
    }

    /// "周波数応答を計算" action: gather the recorded listener signal
    /// (CPU history, or GPU on-device history read back on demand),
    /// then compute the FFT response graph and the Schroeder RT60.
    fn run_analysis(&mut self) {
        let ag = self.acoustic_grid();
        let fs = ag.sample_rate_hz;
        let gpu_history = self.backend == Backend::Gpu && self.acoustic.is_some();
        let signal: Vec<f32> = if gpu_history {
            match self.acoustic.as_ref() {
                Some(ac) => ac.read_history(&self.device, &self.queue, self.acoustic_steps),
                None => Vec::new(),
            }
        } else {
            self.acoustic_history.ordered()
        };
        crate::log::log(&format!(
            "acoustic analysis: {} samples at {fs:.1} Hz (gpu_history={gpu_history})",
            signal.len()
        ));
        if signal.len() < 64 {
            self.freq_points.clear();
            self.rt60_result = None;
            self.analysis_done = true;
            return;
        }
        self.freq_points = response_graph_points(&signal, fs, 20.0, ag.f_max_hz, 240);
        self.rt60_result = estimate_rt60(&signal, fs);
        self.analysis_done = true;
    }

    /// Backend a given mode resolves to on this machine.
    fn resolve_backend(&self, mode: ComputeMode) -> Backend {
        match mode {
            ComputeMode::Auto => {
                if self.software_adapter {
                    Backend::Cpu
                } else {
                    Backend::Gpu
                }
            }
            ComputeMode::Gpu => Backend::Gpu,
            ComputeMode::Cpu => Backend::Cpu,
        }
    }

    /// Switch compute mode. Switching backend resets the current
    /// simulation (state is not transferred between GPU and CPU solvers).
    fn apply_mode(&mut self, mode: ComputeMode) {
        self.mode = mode;
        let mut backend = self.resolve_backend(mode);
        // Lazy GPU sim creation: in a CPU-fallback session the GPU sims do
        // not exist yet. Create them now; on failure stay on CPU and keep
        // the error visible in the panel.
        if backend == Backend::Gpu
            && (self.wave.is_none() || self.fluid.is_none() || self.acoustic.is_none())
        {
            crate::log::log("apply_mode: lazy GPU sim creation start");
            let view = self.display_texture.create_view(&Default::default());
            let sims = create_gpu_sims_blocking(&self.device, self.grid, &view);
            if sims.wave.is_some() {
                self.wave = sims.wave;
            }
            if sims.fluid.is_some() {
                self.fluid = sims.fluid;
            }
            if sims.acoustic.is_some() {
                self.acoustic = sims.acoustic;
            }
            crate::log::log(&format!(
                "apply_mode: lazy GPU sim creation done: wave={} fluid={} acoustic={} error={:?}",
                self.wave.is_some(),
                self.fluid.is_some(),
                self.acoustic.is_some(),
                sims.error
            ));
            match sims.error {
                Some(e) => {
                    self.gpu_error = Some(e);
                    if !self.gpu_sims_any() {
                        backend = Backend::Cpu;
                    }
                }
                None => self.gpu_error = None,
            }
        }
        if backend != self.backend {
            self.backend = backend;
            self.cpu_wave.clear();
            self.cpu_fluid.clear();
            self.cpu_acoustic.clear();
            self.reset_acoustic_state();
            self.reset_requested = true;
            self.probe_history.clear();
            self.probe_value = 0.0;
        }
    }

    /// Upload the CPU solvers' RGBA output to the display texture.
    fn upload_cpu_display(&mut self) {
        match self.module {
            Module::Wave => self.cpu_wave.render_rgba(&mut self.cpu_rgba),
            Module::Fluid => self.cpu_fluid.render_rgba(&mut self.cpu_rgba),
            Module::Acoustic => self.cpu_acoustic.render_rgba(&mut self.cpu_rgba),
        }
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.display_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.cpu_rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * self.grid),
                rows_per_image: Some(self.grid),
            },
            wgpu::Extent3d {
                width: self.grid,
                height: self.grid,
                depth_or_array_layers: 1,
            },
        );
    }

    fn resize(&mut self, size: winit::dpi::PhysicalSize<u32>) {
        if size.width > 0 && size.height > 0 {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    /// Map physical mouse position to grid coordinates, or None if over panel.
    fn mouse_to_grid(&self, window: &winit::window::Window) -> Option<(f32, f32)> {
        let scale = window.scale_factor() as f32;
        let panel_px = PANEL_WIDTH_POINTS * scale;
        let (mx, my) = (self.mouse_pos.0 as f32, self.mouse_pos.1 as f32);
        let w = self.config.width as f32;
        let h = self.config.height as f32;
        if mx < panel_px || mx >= w || my < 0.0 || my >= h {
            return None;
        }
        let gx = (mx - panel_px) / (w - panel_px) * (self.grid as f32 - 1.0);
        let gy = my / h * (self.grid as f32 - 1.0);
        Some((gx, gy))
    }

    /// CPU-side obstacle rasterisation bookkeeping.
    fn rasterise_obstacle(&mut self, gx: f32, gy: f32, value: f32) {
        let r = self.brush_radius;
        let n = self.grid as i32;
        let x0 = (gx - r).floor() as i32;
        let x1 = (gx + r).ceil() as i32;
        let y0 = (gy - r).floor() as i32;
        let y1 = (gy + r).ceil() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                if x < 0 || y < 0 || x >= n || y >= n {
                    continue;
                }
                let dx = x as f32 - gx;
                let dy = y as f32 - gy;
                if dx * dx + dy * dy <= r * r {
                    self.obstacles[(y * n + x) as usize] = value;
                }
            }
        }
        self.obstacles_dirty = true;
    }

    fn poll_probe(&mut self) {
        if let Some(rx) = &self.probe_pending {
            if rx.try_recv().is_ok() {
                let slice = self.probe_staging.slice(..);
                {
                    let data = slice.get_mapped_range();
                    self.probe_value = f32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                }
                self.probe_staging.unmap();
                self.probe_history.push(self.probe_value);
                if self.probe_history.len() > 240 {
                    self.probe_history.remove(0);
                }
                self.probe_pending = None;
            }
        }
    }

    fn frame(&mut self, window: &winit::window::Window) {
        // FPS statistics (CPU)
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 0.0 {
            let fps = 1.0 / dt;
            self.fps_ema = if self.fps_ema == 0.0 { fps } else { self.fps_ema * 0.9 + fps * 0.1 };
        }
        self.frame_index += 1;
        self.poll_probe();

        // Mouse -> CPU obstacle bookkeeping / probe placement
        let grid_pos = self.mouse_to_grid(window);
        // Acoustic pulse fires on the click edge (not while held).
        if self.mouse_down && !self.prev_mouse_down {
            if self.module == Module::Acoustic
                && self.brush == Brush::Inject
                && grid_pos.is_some()
                && self.acoustic_source == AcousticSource::Pulse
            {
                self.pulse_pending = true;
            }
        }
        if self.mouse_down {
            if let Some((gx, gy)) = grid_pos {
                match self.brush {
                    Brush::Obstacle => self.rasterise_obstacle(gx, gy, 1.0),
                    Brush::Erase => self.rasterise_obstacle(gx, gy, 0.0),
                    Brush::Probe => {
                        self.probe_pos = (gx as u32, gy as u32);
                    }
                    Brush::Inject => {
                        self.source_pos = (gx, gy);
                    }
                }
            }
        }

        // ---- egui UI ----
        let module_before = self.module;
        let room_width_before = self.room_width_m;
        let raw_input = self.egui_state.take_egui_input(window);
        let mut new_grid: Option<u32> = None;
        let mut new_mode: Option<ComputeMode> = None;
        let mut analyse_requested = false;
        let mut fire_pulse = false;
        let ctx = self.egui_ctx.clone();
        let full_output = ctx.run(raw_input, |ctx| {
            egui::SidePanel::left("controls")
                .exact_width(PANEL_WIDTH_POINTS)
                .show(ctx, |ui| {
                    ui.heading("Hybrid Sim Studio");
                    match self.backend {
                        Backend::Gpu => {
                            ui.label(format!("Backend: GPU ({})", self.adapter_name));
                        }
                        Backend::Cpu => {
                            ui.label(format!(
                                "Backend: CPU (Rayon, {} threads)",
                                rayon::current_num_threads()
                            ));
                            ui.label(format!("描画アダプタ: {}", self.adapter_name));
                        }
                    }
                    if let Some(err) = &self.gpu_error {
                        ui.colored_label(
                            egui::Color32::RED,
                            format!("GPU初期化エラー: {err}"),
                        );
                        ui.colored_label(
                            egui::Color32::RED,
                            "GPUは使えませんが、CPUモードは利用できます",
                        );
                    }
                    ui.horizontal(|ui| {
                        let mut m = self.mode;
                        ui.selectable_value(&mut m, ComputeMode::Auto, "Auto")
                            .on_hover_text("GPUがあればGPU、無ければCPUで計算します");
                        ui.selectable_value(&mut m, ComputeMode::Gpu, "GPU")
                            .on_hover_text("バックエンドを切り替えると現在のシミュレーションはリセットされます");
                        ui.selectable_value(&mut m, ComputeMode::Cpu, "CPU")
                            .on_hover_text("バックエンドを切り替えると現在のシミュレーションはリセットされます");
                        if m != self.mode {
                            new_mode = Some(m);
                        }
                    });
                    ui.separator();

                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.module, Module::Wave, "Wave 波動");
                        ui.selectable_value(&mut self.module, Module::Fluid, "Fluid 流体");
                        ui.selectable_value(&mut self.module, Module::Acoustic, "Acoustic 音響");
                    });
                    ui.horizontal(|ui| {
                        if ui.button(if self.playing { "⏸ Pause" } else { "▶ Play" }).clicked() {
                            self.playing = !self.playing;
                        }
                        if ui.button("Step").clicked() {
                            self.single_step = true;
                        }
                        if ui.button("Reset").clicked() {
                            self.reset_requested = true;
                        }
                    });

                    ui.label("グリッド解像度");
                    let mut g = self.grid;
                    egui::ComboBox::from_id_source("grid")
                        .selected_text(format!("{g} x {g}"))
                        .show_ui(ui, |ui| {
                            for v in [128u32, 256, 512, 1024] {
                                let label = if v == 1024 {
                                    format!("{v} x {v} (GPU推奨)")
                                } else {
                                    format!("{v} x {v}")
                                };
                                ui.selectable_value(&mut g, v, label);
                            }
                        });
                    if g != self.grid {
                        new_grid = Some(g);
                    }

                    ui.label("品質プリセット");
                    ui.horizontal(|ui| {
                        if ui.button("Standard").clicked() {
                            self.fluid_jacobi = 20;
                            self.fluid_substeps = 1;
                            self.wave_substeps = 1;
                            self.vorticity_on = false;
                        }
                        if ui.button("High").clicked() {
                            self.fluid_jacobi = 40;
                            self.fluid_substeps = 2;
                            self.wave_substeps = 2;
                            self.vorticity_on = true;
                            if self.grid < 512 {
                                new_grid = Some(512);
                            }
                        }
                        if ui.button("Ultra").clicked() {
                            self.fluid_jacobi = 80;
                            self.fluid_substeps = 4;
                            self.wave_substeps = 4;
                            self.vorticity_on = true;
                            new_grid = Some(1024);
                        }
                    });

                    ui.separator();
                    ui.label("ブラシ");
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.brush, Brush::Inject, "注入");
                        ui.selectable_value(&mut self.brush, Brush::Obstacle, "壁");
                        ui.selectable_value(&mut self.brush, Brush::Erase, "壁消去");
                        ui.selectable_value(&mut self.brush, Brush::Probe, "プローブ");
                    });
                    ui.add(egui::Slider::new(&mut self.brush_radius, 1.0..=24.0).text("ブラシ半径"));

                    ui.separator();
                    match self.module {
                        Module::Wave => {
                            ui.label("Wave パラメータ");
                            ui.add(egui::Slider::new(&mut self.wave_damping, 0.90..=1.0).text("減衰"));
                            ui.add(egui::Slider::new(&mut self.wave_speed, 0.05..=0.5).text("波速"));
                            ui.checkbox(&mut self.oscillator, "連続発振源 (音響プレビュー)");
                            ui.add(egui::Slider::new(&mut self.osc_freq, 0.1..=5.0).text("発振 Hz"));
                            ui.horizontal(|ui| {
                                ui.label("サブステップ");
                                for v in [1u32, 2, 4] {
                                    ui.selectable_value(&mut self.wave_substeps, v, v.to_string());
                                }
                            });
                            ui.label(format!(
                                "プローブ ({}, {}): {:.4}",
                                self.probe_pos.0, self.probe_pos.1, self.probe_value
                            ));
                            // Probe history graph (CPU draws from readback values)
                            let (rect, _) = ui.allocate_exact_size(
                                egui::vec2(240.0, 60.0),
                                egui::Sense::hover(),
                            );
                            let painter = ui.painter_at(rect);
                            painter.rect_filled(rect, 2.0, egui::Color32::from_gray(24));
                            let mid = rect.center().y;
                            painter.line_segment(
                                [egui::pos2(rect.left(), mid), egui::pos2(rect.right(), mid)],
                                egui::Stroke::new(1.0_f32, egui::Color32::from_gray(70)),
                            );
                            if self.probe_history.len() > 1 {
                                let pts: Vec<egui::Pos2> = self
                                    .probe_history
                                    .iter()
                                    .enumerate()
                                    .map(|(i, v)| {
                                        let x = rect.left()
                                            + (i as f32 / 239.0) * rect.width();
                                        let y = mid - v.clamp(-1.0, 1.0) * rect.height() * 0.48;
                                        egui::pos2(x, y)
                                    })
                                    .collect();
                                painter.add(egui::Shape::line(
                                    pts,
                                    egui::Stroke::new(1.5_f32, egui::Color32::LIGHT_GREEN),
                                ));
                            }
                        }
                        Module::Fluid => {
                            ui.label("Fluid パラメータ");
                            ui.add(egui::Slider::new(&mut self.dye_dissipation, 0.90..=1.0).text("煙の減衰"));
                            ui.add(egui::Slider::new(&mut self.vel_dissipation, 0.90..=1.0).text("粘性 (散逸で代用)"));
                            ui.add(egui::Slider::new(&mut self.splat_radius, 2.0..=32.0).text("注入半径"));
                            ui.horizontal(|ui| {
                                ui.label("圧力Jacobi反復");
                                for v in [20u32, 40, 80] {
                                    ui.selectable_value(&mut self.fluid_jacobi, v, v.to_string());
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label("サブステップ");
                                for v in [1u32, 2, 4] {
                                    ui.selectable_value(&mut self.fluid_substeps, v, v.to_string());
                                }
                            });
                            ui.checkbox(&mut self.vorticity_on, "渦度増強 (vorticity confinement)");
                            if self.vorticity_on {
                                ui.add(egui::Slider::new(&mut self.vorticity_strength, 0.1..=5.0).text("渦度強さ"));
                            }
                            ui.label("ドラッグで煙と力を注入します");
                        }
                        Module::Acoustic => {
                            let ag = acoustic_grid_params(self.room_width_m, self.grid);
                            ui.label("Acoustic パラメータ (FDTD)");
                            ui.add(egui::Slider::new(&mut self.room_width_m, 2.0..=20.0).text("部屋の幅 m (正方形)"));
                            ui.label(format!("dx: {:.2} mm / dt: {:.1} µs", ag.dx_m * 1000.0, ag.dt_s * 1e6));
                            ui.label(format!("精度限界 f_max: {:.0} Hz (10点/波長)", ag.f_max_hz));
                            ui.add(egui::Slider::new(&mut self.absorption, 0.0..=0.9).text("壁の吸音率"));
                            ui.horizontal(|ui| {
                                ui.label("音源");
                                ui.selectable_value(&mut self.acoustic_source, AcousticSource::Pulse, "Pulse");
                                ui.selectable_value(&mut self.acoustic_source, AcousticSource::Sine, "Sine");
                            });
                            if self.acoustic_source == AcousticSource::Sine {
                                let f_hi = 4000.0f32.min(ag.f_max_hz);
                                if self.sine_freq_hz > f_hi {
                                    self.sine_freq_hz = f_hi;
                                }
                                ui.add(egui::Slider::new(&mut self.sine_freq_hz, 20.0..=f_hi).text("周波数 Hz"));
                            } else if ui.button("パルス発射").clicked() {
                                fire_pulse = true;
                            }
                            ui.horizontal(|ui| {
                                ui.label("ステップ/フレーム");
                                for v in [10u32, 50, 200, 1000] {
                                    ui.selectable_value(&mut self.step_budget, v, v.to_string());
                                }
                            });
                            ui.label(format!(
                                "音源 ({:.0}, {:.0}) / リスナー ({}, {})",
                                self.source_pos.0, self.source_pos.1, self.probe_pos.0, self.probe_pos.1
                            ));
                            ui.label(format!("シミュレーション時間: {:.1} ms", self.acoustic_sim_time * 1000.0));
                            if self.acoustic_real_time > 0.0 {
                                ui.label(format!(
                                    "実行速度: {:.2} x (sim秒/実秒)",
                                    self.acoustic_sim_time / self.acoustic_real_time
                                ));
                            }
                            let recorded_s = (self.acoustic_steps.min(HISTORY_CAP as u64) as f32) * ag.dt_s;
                            let cap_s = HISTORY_CAP as f32 * ag.dt_s;
                            ui.label(format!("記録: {recorded_s:.2} s / 最大 {cap_s:.2} s"));
                            if ui.button("周波数応答を計算").clicked() {
                                analyse_requested = true;
                            }
                            if self.analysis_done {
                                if let Some(t60) = self.rt60_result {
                                    ui.label(format!("RT60 推定: {t60:.2} s"));
                                } else {
                                    ui.label("RT60: 測定不可（減衰不足）");
                                }
                            }
                            // Frequency response graph (log-freq, dB).
                            if !self.freq_points.is_empty() {
                                let (rect, _) = ui.allocate_exact_size(
                                    egui::vec2(240.0, 80.0),
                                    egui::Sense::hover(),
                                );
                                let painter = ui.painter_at(rect);
                                painter.rect_filled(rect, 2.0, egui::Color32::from_gray(24));
                                // -30 dB gridline
                                let y30 = rect.top() + rect.height() * 0.5;
                                painter.line_segment(
                                    [egui::pos2(rect.left(), y30), egui::pos2(rect.right(), y30)],
                                    egui::Stroke::new(1.0_f32, egui::Color32::from_gray(70)),
                                );
                                let pts: Vec<egui::Pos2> = self
                                    .freq_points
                                    .iter()
                                    .enumerate()
                                    .map(|(i, (_, db))| {
                                        let x = rect.left()
                                            + (i as f32 / (self.freq_points.len() - 1).max(1) as f32)
                                                * rect.width();
                                        let y = rect.top()
                                            + ((-db.clamp(0.0, 60.0)) / 60.0) * rect.height();
                                        egui::pos2(x, y)
                                    })
                                    .collect();
                                painter.add(egui::Shape::line(
                                    pts,
                                    egui::Stroke::new(1.5_f32, egui::Color32::LIGHT_BLUE),
                                ));
                                ui.label("周波数応答 (20 Hz – f_max, 0 ～ -60 dB)");
                            }
                        }
                    }

                    ui.separator();
                    ui.label(format!("FPS: {:.1}", self.fps_ema));
                    ui.label(format!("ステップ時間: {:.2} ms", self.step_ms_ema));
                    match self.backend {
                        Backend::Gpu => {
                            ui.label("CPU: UI / 障害物 / 統計 / プローブ解析");
                            ui.label("GPU: シミュレーション本体 (Compute Shader)");
                        }
                        Backend::Cpu => {
                            ui.label("CPU: UI / 障害物 / 統計 + シミュレーション本体 (Rayon)");
                            ui.label("GPU: 表示のみ (テクスチャ描画)");
                        }
                    }
                });
        });
        self.egui_state
            .handle_platform_output(window, full_output.platform_output);

        if let Some(g) = new_grid {
            self.rebuild_grid(g);
        }
        if let Some(m) = new_mode {
            self.apply_mode(m);
        }
        if (self.room_width_m - room_width_before).abs() > f32::EPSILON {
            // dt changed: recorded history no longer matches the sample
            // rate, so the acoustic run starts over.
            self.reset_requested = true;
        }
        if fire_pulse {
            self.pulse_pending = true;
        }
        if analyse_requested {
            self.run_analysis();
        }
        if self.module != module_before && self.backend == Backend::Cpu {
            // Show the newly selected module's CPU field right away.
            self.upload_cpu_display();
        }

        // ---- Simulation steps (GPU) ----
        let step_start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });

        if self.obstacles_dirty {
            if let Some(w) = &self.wave {
                w.upload_obstacles(&self.queue, &self.obstacles);
            }
            if let Some(f) = &self.fluid {
                f.upload_obstacles(&self.queue, &self.obstacles);
            }
            if let Some(a) = &self.acoustic {
                a.upload_obstacles(&self.queue, &self.obstacles);
            }
            self.cpu_wave.set_obstacles(&self.obstacles);
            self.cpu_fluid.set_obstacles(&self.obstacles);
            self.cpu_acoustic.set_obstacles(&self.obstacles);
            self.obstacles_dirty = false;
        }
        if self.reset_requested {
            if let Some(w) = &self.wave {
                w.clear(&mut encoder);
            }
            if let Some(f) = &self.fluid {
                f.clear(&mut encoder);
            }
            if let Some(a) = &self.acoustic {
                a.clear(&mut encoder);
            }
            self.cpu_wave.clear();
            self.cpu_fluid.clear();
            self.cpu_acoustic.clear();
            self.reset_acoustic_state();
            self.reset_requested = false;
            if self.backend == Backend::Cpu {
                // Show the cleared field immediately, even while paused.
                self.upload_cpu_display();
            }
        }

        let do_step = self.playing || self.single_step;
        let was_single_step = self.single_step;
        self.single_step = false;
        if self.module == Module::Acoustic && self.playing {
            self.acoustic_real_time += dt as f64;
        }
        let mut schedule_probe = false;
        // Per-module effective GPU use: even in GPU backend, a module whose
        // GPU sim failed to create falls back to the CPU step for that module.
        let use_gpu = self.backend == Backend::Gpu
            && match self.module {
                Module::Wave => self.wave.is_some(),
                Module::Fluid => self.fluid.is_some(),
                Module::Acoustic => self.acoustic.is_some(),
            };
        if do_step && !use_gpu {
            // ---- CPU solvers (Rayon) -> RGBA -> display texture ----
            match self.module {
                Module::Wave => {
                    let inject = if self.mouse_down && self.brush == Brush::Inject {
                        grid_pos.map(|_| 1.6).unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let osc_value = if self.oscillator {
                        self.osc_phase += dt * self.osc_freq * std::f32::consts::TAU;
                        (self.osc_phase.sin()) * 0.9
                    } else {
                        0.0
                    };
                    let mut p = WaveParams::default();
                    p.width = self.grid;
                    p.height = self.grid;
                    p.damping = self.wave_damping;
                    p.speed = self.wave_speed;
                    if let Some((gx, gy)) = grid_pos {
                        p.inject_x = gx;
                        p.inject_y = gy;
                    }
                    p.inject_strength = inject;
                    p.inject_radius = self.brush_radius;
                    p.osc_value = osc_value;
                    p.osc_x = self.source_pos.0;
                    p.osc_y = self.source_pos.1;
                    self.cpu_wave.step(&p);
                    for _ in 1..self.wave_substeps {
                        self.cpu_wave.step(&p);
                    }
                    // Probe reads the CPU array directly — no staging buffer.
                    self.probe_value = self.cpu_wave.probe(self.probe_pos.0, self.probe_pos.1);
                    if self.frame_index % 15 == 0 {
                        self.probe_history.push(self.probe_value);
                        if self.probe_history.len() > 240 {
                            self.probe_history.remove(0);
                        }
                    }
                }
                Module::Fluid => {
                    let mut p = FluidParams::default();
                    p.width = self.grid;
                    p.height = self.grid;
                    p.dye_dissipation = self.dye_dissipation;
                    p.vel_dissipation = self.vel_dissipation;
                    p.splat_radius = self.splat_radius;
                    p.vorticity_strength = if self.vorticity_on {
                        self.vorticity_strength
                    } else {
                        0.0
                    };
                    if self.mouse_down && self.brush == Brush::Inject {
                        if let Some((gx, gy)) = grid_pos {
                            p.splat_active = 1.0;
                            p.splat_x = gx;
                            p.splat_y = gy;
                            if let Some((px, py)) = self.prev_grid_pos {
                                p.splat_dx = (gx - px) * 0.02;
                                p.splat_dy = (gy - py) * 0.02;
                            }
                            self.splat_hue = (self.splat_hue + 0.002) % 1.0;
                            let (r, g, b) = hue_to_rgb(self.splat_hue);
                            p.splat_r = r;
                            p.splat_g = g;
                            p.splat_b = b;
                        }
                    }
                    self.cpu_fluid.step(&p, self.fluid_jacobi);
                    if self.fluid_substeps > 1 {
                        // Substeps 2+: no new splat, just advance the field.
                        let mut p2 = p;
                        p2.splat_active = 0.0;
                        for _ in 1..self.fluid_substeps {
                            self.cpu_fluid.step(&p2, self.fluid_jacobi);
                        }
                    }
                }
                Module::Acoustic => {
                    let ag = self.acoustic_grid();
                    let steps = if was_single_step { 1 } else { self.step_budget };
                    for _ in 0..steps {
                        let mut p = AcousticParams::default();
                        p.width = self.grid;
                        p.height = self.grid;
                        p.courant = ag.courant;
                        p.absorption = self.absorption;
                        p.listener_x = self.probe_pos.0;
                        p.listener_y = self.probe_pos.1;
                        p.step_index = self.acoustic_steps as u32;
                        if self.pulse_pending {
                            p.inject_x = self.source_pos.0;
                            p.inject_y = self.source_pos.1;
                            p.inject_strength = 2.0;
                            p.inject_radius = 3.0;
                            self.pulse_pending = false;
                        }
                        if self.acoustic_source == AcousticSource::Sine {
                            let phase = std::f32::consts::TAU
                                * self.sine_freq_hz
                                * self.acoustic_sim_time as f32;
                            p.osc_value = phase.sin() * 0.9;
                            p.osc_x = self.source_pos.0;
                            p.osc_y = self.source_pos.1;
                            p.osc_radius = 3.0;
                        }
                        self.cpu_acoustic.step(&p);
                        let v = self.cpu_acoustic.probe(self.probe_pos.0, self.probe_pos.1);
                        self.acoustic_history.push(v);
                        self.probe_value = v;
                        self.acoustic_steps += 1;
                        self.acoustic_sim_time += ag.dt_s as f64;
                    }
                }
            }
            self.upload_cpu_display();
        } else if do_step {
            match self.module {
                Module::Wave => {
                    let inject = if self.mouse_down && self.brush == Brush::Inject {
                        grid_pos.map(|_| 1.6).unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let osc_value = if self.oscillator {
                        self.osc_phase += dt * self.osc_freq * std::f32::consts::TAU;
                        (self.osc_phase.sin()) * 0.9
                    } else {
                        0.0
                    };
                    let mut p = WaveParams::default();
                    p.width = self.grid;
                    p.height = self.grid;
                    p.damping = self.wave_damping;
                    p.speed = self.wave_speed;
                    if let Some((gx, gy)) = grid_pos {
                        p.inject_x = gx;
                        p.inject_y = gy;
                    }
                    p.inject_strength = inject;
                    p.inject_radius = self.brush_radius;
                    p.osc_value = osc_value;
                    p.osc_x = self.source_pos.0;
                    p.osc_y = self.source_pos.1;
                    // use_gpu guarantees the Wave GPU sim exists here.
                    if let Some(wave) = self.wave.as_mut() {
                        wave.step(&self.queue, &mut encoder, &p);
                        for _ in 1..self.wave_substeps {
                            wave.step(&self.queue, &mut encoder, &p);
                        }
                    }
                    // Probe readback every 15 steps, one cell only.
                    if self.probe_pending.is_none() && self.frame_index % 15 == 0 {
                        if let Some(wave) = self.wave.as_ref() {
                            let idx = (self.probe_pos.1 * self.grid + self.probe_pos.0) as u64;
                            encoder.copy_buffer_to_buffer(
                                wave.curr_buffer(),
                                idx * 4,
                                &self.probe_staging,
                                0,
                                4,
                            );
                            schedule_probe = true;
                        }
                    }
                }
                Module::Fluid => {
                    let mut p = FluidParams::default();
                    p.width = self.grid;
                    p.height = self.grid;
                    p.dye_dissipation = self.dye_dissipation;
                    p.vel_dissipation = self.vel_dissipation;
                    p.splat_radius = self.splat_radius;
                    p.vorticity_strength = if self.vorticity_on {
                        self.vorticity_strength
                    } else {
                        0.0
                    };
                    if self.mouse_down && self.brush == Brush::Inject {
                        if let Some((gx, gy)) = grid_pos {
                            p.splat_active = 1.0;
                            p.splat_x = gx;
                            p.splat_y = gy;
                            if let Some((px, py)) = self.prev_grid_pos {
                                p.splat_dx = (gx - px) * 0.02;
                                p.splat_dy = (gy - py) * 0.02;
                            }
                            // Cycle dye colour slowly (CPU-side bookkeeping).
                            self.splat_hue = (self.splat_hue + 0.002) % 1.0;
                            let (r, g, b) = hue_to_rgb(self.splat_hue);
                            p.splat_r = r;
                            p.splat_g = g;
                            p.splat_b = b;
                        }
                    }
                    // use_gpu guarantees the Fluid GPU sim exists here.
                    if let Some(fluid) = self.fluid.as_mut() {
                        fluid.step(&self.queue, &mut encoder, &p, self.fluid_jacobi);
                        if self.fluid_substeps > 1 {
                            let mut p2 = p;
                            p2.splat_active = 0.0;
                            for _ in 1..self.fluid_substeps {
                                fluid.step(&self.queue, &mut encoder, &p2, self.fluid_jacobi);
                            }
                        }
                    }
                }
                Module::Acoustic => {
                    let ag = self.acoustic_grid();
                    let steps = if was_single_step { 1 } else { self.step_budget };
                    // use_gpu guarantees the Acoustic GPU sim exists here.
                    // The shader records the listener sample every step
                    // into the on-device history ring buffer.
                    for _ in 0..steps {
                        let mut p = AcousticParams::default();
                        p.width = self.grid;
                        p.height = self.grid;
                        p.courant = ag.courant;
                        p.absorption = self.absorption;
                        p.listener_x = self.probe_pos.0;
                        p.listener_y = self.probe_pos.1;
                        p.step_index = self.acoustic_steps as u32;
                        if self.pulse_pending {
                            p.inject_x = self.source_pos.0;
                            p.inject_y = self.source_pos.1;
                            p.inject_strength = 2.0;
                            p.inject_radius = 3.0;
                            self.pulse_pending = false;
                        }
                        if self.acoustic_source == AcousticSource::Sine {
                            let phase = std::f32::consts::TAU
                                * self.sine_freq_hz
                                * self.acoustic_sim_time as f32;
                            p.osc_value = phase.sin() * 0.9;
                            p.osc_x = self.source_pos.0;
                            p.osc_y = self.source_pos.1;
                            p.osc_radius = 3.0;
                        }
                        if let Some(ac) = self.acoustic.as_mut() {
                            ac.step(&self.queue, &mut encoder, &p);
                        }
                        self.acoustic_steps += 1;
                        self.acoustic_sim_time += ag.dt_s as f64;
                    }
                    // Probe snapshot for the panel (one cell, every 15
                    // frames — same staging machinery as Wave).
                    if self.probe_pending.is_none() && self.frame_index % 15 == 0 {
                        if let Some(ac) = self.acoustic.as_ref() {
                            let idx = (self.probe_pos.1 * self.grid + self.probe_pos.0) as u64;
                            encoder.copy_buffer_to_buffer(
                                ac.curr_buffer(),
                                idx * 4,
                                &self.probe_staging,
                                0,
                                4,
                            );
                            schedule_probe = true;
                        }
                    }
                }
            }
        } else if self.module == Module::Fluid {
            // Keep the display texture fresh even when paused (dye buffer -> texture).
            let mut p = FluidParams::default();
            p.width = self.grid;
            p.height = self.grid;
            // A zero-force step would still advect; instead do nothing when paused.
            let _ = &mut p;
        }
        self.prev_grid_pos = if self.mouse_down { grid_pos } else { None };
        self.prev_mouse_down = self.mouse_down;
        let step_ms = step_start.elapsed().as_secs_f32() * 1000.0;
        self.step_ms_ema = if self.step_ms_ema == 0.0 {
            step_ms
        } else {
            self.step_ms_ema * 0.9 + step_ms * 0.1
        };

        // ---- Render sim to surface ----
        let frame_out = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(_) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
        };
        let view = frame_out
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // Update view uniform (panel width in physical pixels)
        let scale = window.scale_factor() as f32;
        self.queue.write_buffer(
            &self.view_uniform,
            0,
            bytemuck::bytes_of(&ViewParams {
                panel_px: PANEL_WIDTH_POINTS * scale,
                window_w: self.config.width as f32,
                window_h: self.config.height as f32,
                _pad: 0.0,
            }),
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sim render"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_bind_group(0, &self.render_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- egui render on top ----
        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            // Use the tessellation's pixels_per_point (not the window scale
            // factor, which can diverge) so update_buffers/render agree with
            // the geometry egui produced.
            pixels_per_point: full_output.pixels_per_point,
        };
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        // Required before Renderer::render: (re)build the vertex/index
        // buffers for this frame's paint jobs. Without this call the
        // renderer's buffer slices are empty and render() panics on
        // `index_buffer_slices.next().unwrap()` (egui-wgpu renderer.rs) on
        // the very first frame — the v0.2.0/v0.2.1 white-screen crash.
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui render"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer
                .render(&mut pass, &paint_jobs, &screen_descriptor);
        }
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit([encoder.finish()]);
        frame_out.present();
        if !self.first_frame_logged {
            self.first_frame_logged = true;
            crate::log::log(&format!(
                "first frame rendered (backend={:?}, module={:?})",
                self.backend, self.module
            ));
        }

        if schedule_probe && self.probe_pending.is_none() {
            let (tx, rx) = channel();
            self.probe_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    if result.is_ok() {
                        let _ = tx.send(());
                    }
                });
            self.probe_pending = Some(rx);
        }
        // Drive map callbacks.
        let _ = self.device.poll(wgpu::Maintain::Poll);
    }
}

/// Add an adapter to the candidate list, deduplicated by
/// name + device type + backend (the same GPU appears once per backend).
fn add_candidate(
    candidates: &mut Vec<wgpu::Adapter>,
    keys: &mut Vec<String>,
    adapter: wgpu::Adapter,
) {
    let info = adapter.get_info();
    let key = format!("{:?}|{:?}|{}", info.backend, info.device_type, info.name);
    if !keys.contains(&key) {
        keys.push(key);
        candidates.push(adapter);
    }
}

/// The GPU sims, each fault-isolated (see create_gpu_sims).
struct GpuSims {
    wave: Option<WaveSim>,
    fluid: Option<FluidSim>,
    acoustic: Option<AcousticSim>,
    error: Option<String>,
}

/// Create the GPU sims with validation fault isolation: each sim is built
/// inside its own error scope; a validation error discards that sim and is
/// returned as a message instead of poisoning the whole app. The caller
/// decides whether the session continues on the CPU solvers.
async fn create_gpu_sims(
    device: &wgpu::Device,
    grid: u32,
    display_view: &wgpu::TextureView,
) -> GpuSims {
    let mut errors: Vec<String> = Vec::new();

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let wave = WaveSim::new(device, grid, grid, display_view);
    device.poll(wgpu::Maintain::Wait);
    let wave = match device.pop_error_scope().await {
        Some(e) => {
            crate::log::log(&format!("GPU WaveSim creation FAILED: {e}"));
            errors.push(format!("Wave: {e}"));
            None
        }
        None => Some(wave),
    };

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let fluid = FluidSim::new(device, grid, grid, display_view);
    device.poll(wgpu::Maintain::Wait);
    let fluid = match device.pop_error_scope().await {
        Some(e) => {
            crate::log::log(&format!("GPU FluidSim creation FAILED: {e}"));
            errors.push(format!("Fluid: {e}"));
            None
        }
        None => Some(fluid),
    };

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let acoustic = AcousticSim::new(device, grid, grid, display_view);
    device.poll(wgpu::Maintain::Wait);
    let acoustic = match device.pop_error_scope().await {
        Some(e) => {
            crate::log::log(&format!("GPU AcousticSim creation FAILED: {e}"));
            errors.push(format!("Acoustic: {e}"));
            None
        }
        None => Some(acoustic),
    };

    let error = if errors.is_empty() {
        None
    } else {
        Some(errors.join("; "))
    };
    GpuSims {
        wave,
        fluid,
        acoustic,
        error,
    }
}

/// Blocking wrapper around create_gpu_sims for the (non-async) UI paths:
/// backend switches and grid rebuilds. Safe because create_gpu_sims polls
/// the device with Maintain::Wait before awaiting each pop_error_scope.
fn create_gpu_sims_blocking(
    device: &wgpu::Device,
    grid: u32,
    display_view: &wgpu::TextureView,
) -> GpuSims {
    pollster::block_on(create_gpu_sims(device, grid, display_view))
}

fn create_display_texture(device: &wgpu::Device, grid: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sim display"),
        size: wgpu::Extent3d {
            width: grid,
            height: grid,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn hue_to_rgb(h: f32) -> (f32, f32, f32) {
    let x = h * 6.0;
    let i = x.floor() as i32;
    let f = x - i as f32;
    match i % 6 {
        0 => (1.0, f, 0.0),
        1 => (1.0 - f, 1.0, 0.0),
        2 => (0.0, 1.0, f),
        3 => (0.0, 1.0 - f, 1.0),
        4 => (f, 0.0, 1.0),
        _ => (1.0, 0.0, 1.0 - f),
    }
}

/// Candidate system fonts with Japanese glyphs, tried in order.
/// egui's bundled default font has no Japanese glyphs, so without this
/// every Japanese UI string renders as tofu (□). The first file that
/// can be read is registered as the preferred font for both the
/// Proportional and Monospace families. No font is bundled with the
/// exe, so the binary size is unchanged.
const JP_FONT_CANDIDATES: &[&str] = &[
    // Windows
    r"C:\Windows\Fonts\msgothic.ttc",
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\meiryob.ttc",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\YuGothR.ttc",
    r"C:\Windows\Fonts\NotoSansJP-VF.ttf",
    // Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    // macOS
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
];

fn install_japanese_font(ctx: &egui::Context) {
    for path in JP_FONT_CANDIDATES {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        // .ttc files are loaded as their first face by ab_glyph, which
        // is what we want for msgothic / meiryo / NotoSansCJK.
        let mut definitions = egui::FontDefinitions::default();
        definitions.font_data.insert(
            "system_jp".to_owned(),
            egui::FontData::from_owned(bytes),
        );
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            definitions
                .families
                .entry(family)
                .or_default()
                .insert(0, "system_jp".to_owned());
        }
        ctx.set_fonts(definitions);
        crate::log::log(&format!("Japanese font loaded: {path}"));
        return;
    }
    crate::log::log("no Japanese font found, using default font");
}

pub fn run() {
    // Logging first: release builds have no console, so the log file is
    // the only place a startup panic can be diagnosed from.
    crate::log::init();
    crate::log::install_panic_hook();
    crate::log::log(&format!(
        "startup start: Hybrid Sim Studio v{}, log file: {}",
        env!("CARGO_PKG_VERSION"),
        crate::log::path().display()
    ));
    let event_loop = winit::event_loop::EventLoop::new().expect("event loop");
    let window = Arc::new(
        winit::window::WindowBuilder::new()
            .with_title(concat!("Hybrid Sim Studio v", env!("CARGO_PKG_VERSION")))
            .with_inner_size(winit::dpi::LogicalSize::new(1100.0, 760.0))
            .build(&event_loop)
            .expect("window"),
    );
    crate::log::log("window created (winit)");
    let mut app = pollster::block_on(App::new(window.clone()));
    crate::log::log(&format!(
        "App::new done: backend mode decided: mode={:?} backend={:?} adapter={:?}",
        app.mode, app.backend, app.adapter_name
    ));

    let _ = event_loop.run(move |event, elwt| {
        elwt.set_control_flow(winit::event_loop::ControlFlow::Poll);
        match event {
            winit::event::Event::WindowEvent { event, .. } => {
                let _ = app.egui_state.on_window_event(&window, &event);
                match event {
                winit::event::WindowEvent::CloseRequested => elwt.exit(),
                winit::event::WindowEvent::Resized(size) => app.resize(size),
                winit::event::WindowEvent::CursorMoved { position, .. } => {
                    app.mouse_pos = (position.x, position.y);
                }
                winit::event::WindowEvent::MouseInput { state, button, .. } => {
                    if button == winit::event::MouseButton::Left {
                        app.mouse_down = state == winit::event::ElementState::Pressed;
                        if !app.mouse_down {
                            app.prev_grid_pos = None;
                        }
                    }
                }
                winit::event::WindowEvent::RedrawRequested => {
                    app.frame(&window);
                }
                _ => {}
                }
            }
            winit::event::Event::AboutToWait => {
                window.request_redraw();
            }
            _ => {}
        }
    });
}
