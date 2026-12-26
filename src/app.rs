//! Application shell: winit window + egui panel + wgpu surface.
//! CPU side (hybrid division): UI, obstacle rasterisation bookkeeping,
//! FPS/step statistics, probe readback handling and graph history.
//! GPU side: all simulation math (see wave.rs / fluid.rs).

use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Instant;

use crate::acoustic::{
    acoustic3d_memory_mb, acoustic_grid_params_3d, acoustic_grid_params_rect,
    average_band_metrics, average_metrics, boundary_bytes_2d, boundary_bytes_3d,
    boundary_filter_k, energy_average_response, ir_metrics, material_presets, octave_metrics,
    smooth_third_octave, voxel_index, Acoustic3dParams, Acoustic3dSim, AcousticGrid3d,
    AcousticParams, AcousticSim, BandMetrics, HistoryBuffer, IrMetrics, Material, SlicePlane,
    CUSTOM_MATERIAL_INDEX, FACE_NAMES, GRID3D_SIZES, HISTORY_CAP, MAX_LISTENERS,
};
use crate::cpu::{CpuAcoustic3dSim, CpuAcousticSim, CpuFluidSim, CpuWaveSim};
use crate::export::{
    response_csv, waveform_csv_multi, write_png, write_wav_multi, AnalysisMeta, ListenerExport,
};
use crate::fluid::{Emitter, FluidParams, FluidSim, MAX_EMITTERS};
use crate::project::{
    encode_material_map, encode_obstacles, encode_voxels, MaterialState, ProjectFile,
};
use crate::view3d::{
    apply_box, apply_layout_preset, cell_centre_m, material_color, metres_to_cell, plane_quad,
    pressure_planes, surface_voxels, Camera, LayoutPreset, Projector, SurfaceVoxel, Vec3,
    MAX_DRAWN_BOXES, ROOM_PRESETS,
};
use crate::wave::{WaveParams, WaveSim};

pub const PANEL_WIDTH_POINTS: f32 = 280.0;

/// Storage buffers needed by the widest compute shader stage.
/// Acoustic 2D/3D each bind seven; request eight for headroom.
/// A regression test counts the acoustic WGSL declarations and
/// fails if a future shader change outgrows this request.
const MAX_STORAGE_BUFFERS_NEEDED: u32 = 8;
/// Largest single storage-buffer binding: one 256^3 f32 field.
const MAX_STORAGE_BUFFER_BINDING_SIZE_NEEDED: u32 = 256 * 256 * 256 * 4;
/// Largest buffer created anywhere in the app (same 256^3 field).
const MAX_BUFFER_SIZE_NEEDED: u64 = MAX_STORAGE_BUFFER_BINDING_SIZE_NEEDED as u64;
/// Largest workgroup-memory tile (3D acoustic: 10x10x6 f32).
const MAX_COMPUTE_WORKGROUP_STORAGE_SIZE_NEEDED: u32 = 10 * 10 * 6 * 4;
/// Largest workgroup: 16x16, 8x8x4 and 256x1x1 are all 256.
const MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP_NEEDED: u32 = 256;
/// Largest dispatch dimension: 100k particles / 256 threads.
const MAX_COMPUTE_WORKGROUPS_PER_DIMENSION_NEEDED: u32 = 391;

/// Device limits to request from an adapter.
///
/// Start from wgpu's conservative downlevel set, then raise only
/// the limits our shaders/buffers actually need. Every raised
/// value is clamped to what the adapter reports, so a limited
/// adapter can still create a device and let only the affected
/// module fall back to CPU. In particular, downlevel defaults cap
/// storage buffers per shader stage at four, while both acoustic
/// shaders bind seven; requesting that cap made Acoustic GPU
/// creation fail validation on otherwise capable GPUs.
fn required_device_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());

    limits.max_storage_buffers_per_shader_stage =
        MAX_STORAGE_BUFFERS_NEEDED.min(adapter_limits.max_storage_buffers_per_shader_stage);
    limits.max_storage_buffer_binding_size = limits
        .max_storage_buffer_binding_size
        .max(MAX_STORAGE_BUFFER_BINDING_SIZE_NEEDED)
        .min(adapter_limits.max_storage_buffer_binding_size);
    limits.max_buffer_size = limits
        .max_buffer_size
        .max(MAX_BUFFER_SIZE_NEEDED)
        .min(adapter_limits.max_buffer_size);
    limits.max_compute_workgroup_storage_size = limits
        .max_compute_workgroup_storage_size
        .max(MAX_COMPUTE_WORKGROUP_STORAGE_SIZE_NEEDED)
        .min(adapter_limits.max_compute_workgroup_storage_size);
    limits.max_compute_invocations_per_workgroup = limits
        .max_compute_invocations_per_workgroup
        .max(MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP_NEEDED)
        .min(adapter_limits.max_compute_invocations_per_workgroup);
    limits.max_compute_workgroup_size_x = limits
        .max_compute_workgroup_size_x
        .max(16)
        .min(adapter_limits.max_compute_workgroup_size_x);
    limits.max_compute_workgroup_size_y = limits
        .max_compute_workgroup_size_y
        .max(16)
        .min(adapter_limits.max_compute_workgroup_size_y);
    limits.max_compute_workgroup_size_z = limits
        .max_compute_workgroup_size_z
        .max(4)
        .min(adapter_limits.max_compute_workgroup_size_z);
    limits.max_compute_workgroups_per_dimension = limits
        .max_compute_workgroups_per_dimension
        .max(MAX_COMPUTE_WORKGROUPS_PER_DIMENSION_NEEDED)
        .min(adapter_limits.max_compute_workgroups_per_dimension);

    limits
}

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
    /// Place/move the selected fluid emitter (v0.7, Fluid only).
    Emitter,
}

/// Shape used by the wall (Obstacle / Erase) brushes (v0.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WallTool {
    /// Freehand disc stamps (v0.3 behaviour).
    Point,
    /// Straight line: stamps along the drag segment.
    Line,
    /// Rectangle outline: committed on mouse release.
    Rect,
    /// 3D only (v0.8): drag a rectangle on the slice, fill the box
    /// over the chosen depth range on release.
    BoxPlace,
    /// 3D only (v0.8): same, but clears the box.
    BoxErase,
}

/// Draggable acoustic marker (v0.8): the source or listener i.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MarkerId {
    Source,
    Listener(usize),
}

/// Side-panel tabs (v0.5 UI reorganisation). Switching tabs only
/// changes what is drawn; simulation state is untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PanelTab {
    /// Grid, backend, quality, module parameters, particles.
    Simulation,
    /// Brushes, wall tools, materials.
    Edit,
    /// Room/source/listener (Acoustic) or oscillator/probe (Wave).
    SourceListener,
    /// Waveform/response graphs, ISO metrics, analysis button.
    Analysis,
    /// Project save/load and exports.
    Project,
}

/// One listener's analysis results (v0.5).
struct ListenerAnalysis {
    /// Display label of the listener position: "(x, y)" in 2D,
    /// "(x, y, z)" in 3D (v0.6).
    pos_label: String,
    broadband: IrMetrics,
    bands: Vec<BandMetrics>,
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
    cpu_acoustic3d: CpuAcoustic3dSim,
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
    /// Current display-texture edge length. The texture is
    /// grid-sized for the 2D modules and grid3d-sized while the
    /// 3D acoustic mode is active; a mismatch triggers a rebuild.
    display_size: u32,
    /// GPU sims are created lazily / fault-isolated (see create_gpu_sims):
    /// a GPU sim that fails validation becomes None and its module falls
    /// back to the CPU solver instead of killing the whole app.
    wave: Option<WaveSim>,
    fluid: Option<FluidSim>,
    acoustic: Option<AcousticSim>,
    acoustic3d: Option<Acoustic3dSim>,
    /// Short per-module GPU creation failures. A listed module runs
    /// on its CPU solver; unlisted modules may still use the GPU.
    gpu_errors: Vec<String>,
    obstacles: Vec<f32>,
    obstacles_dirty: bool,
    /// Material id per cell (meaningful on wall cells, v0.5).
    material_map: Vec<u8>,
    /// Material table (presets + editable custom at index 8).
    materials: Vec<Material>,
    /// Material assigned by the wall brush.
    selected_material: usize,
    /// Material id applied at the outer boundary.
    outer_material: usize,
    /// Material table / map / outer selection changed: re-upload.
    materials_dirty: bool,
    /// Active side-panel tab (v0.5).
    active_tab: PanelTab,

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
    /// Continuous fluid emitters (v0.7, 1..=MAX_EMITTERS).
    emitters: Vec<Emitter>,
    /// Emitter selected in the UI / moved by the emitter brush.
    selected_emitter: usize,
    /// Fluid sim clock in seconds (emitter pulse phases).
    fluid_sim_time: f32,
    /// Acoustic steps executed in the last frame (MCUPS display).
    acoustic_steps_last_frame: u32,

    // Quality controls (v0.3 Part A)
    wave_substeps: u32,
    fluid_substeps: u32,
    fluid_jacobi: u32,
    vorticity_on: bool,
    vorticity_strength: f32,

    // Acoustic controls + state (v0.3 Part B, materials/listeners v0.5)
    room_width_m: f32,
    room_height_m: f32,
    acoustic_source: AcousticSource,
    sine_freq_hz: f32,
    step_budget: u32,
    /// Listener positions (1..=MAX_LISTENERS). probe_pos mirrors
    /// listeners[0] for the shared probe display.
    listeners: Vec<(u32, u32)>,

    // 3D acoustic state (v0.6). Axes: x = width, y = depth, z = height.
    /// Dimension toggle: false = 2D, true = 3D.
    acoustic_3d: bool,
    /// 3D grid edge length (one of GRID3D_SIZES).
    grid3d: u32,
    /// Room depth in metres (y extent, 3D only).
    room_depth_m: f32,
    /// Voxel map: 0 = air, v > 0 = wall with material id v - 1.
    voxels: Vec<u8>,
    voxels_dirty: bool,
    /// Room-face material ids [x-, x+, y-, y+, z-（床）, z+（天井）].
    face_materials: [usize; 6],
    /// Slice plane shown/edited in the central view.
    slice_plane: SlicePlane,
    /// Slice index along the out-of-plane axis.
    slice_index: u32,
    /// 3D source position in voxel coordinates.
    source3d: (f32, f32, f32),
    /// 3D listener positions (1..=MAX_LISTENERS).
    listeners3d: Vec<(u32, u32, u32)>,
    /// Out-of-plane coordinate used when placing the source or a
    /// listener by clicking on a slice.
    place_coord: u32,
    /// Slice currently shown in the display texture (3D); used to
    /// refresh the view on slice changes while paused.
    slice_drawn: Option<(SlicePlane, u32)>,
    // 3D view + intuitive editing (v0.8). Camera/view toggles are
    // app state only; the project format is unchanged.
    /// True = 3Dビュー, false = スライス表示 (3D acoustic only).
    view3d_mode: bool,
    camera3d: Camera,
    show_walls3d: bool,
    show_pressure3d: bool,
    show_links3d: bool,
    /// Cached surface voxels for box drawing (rebuilt when the
    /// voxel map changes) and whether stride sampling kicked in.
    surface_cache: Vec<SurfaceVoxel>,
    surface_capped: bool,
    surface_cache_grid: u32,
    /// Box tool depth range along the slice out-of-plane axis (m).
    box_depth_start_m: f32,
    box_depth_end_m: f32,
    box_full_depth: bool,
    /// Marker currently being dragged (slice or 3D view).
    drag_marker: Option<MarkerId>,
    /// Marker position when the drag started (listener move =>
    /// recording reset on release if it changed).
    drag_marker_start: Option<(u32, u32, u32)>,
    /// Accumulated fractional out-of-plane shift during a
    /// Shift+drag in the slice view.
    drag_shift_accum: f32,
    /// Raw input state beyond left button (v0.8 camera/drag).
    mouse_right_down: bool,
    mouse_mid_down: bool,
    shift_down: bool,
    /// Wheel delta accumulated since the last frame (lines).
    wheel_delta: f32,
    /// Previous mouse position in egui points (drag deltas).
    prev_mouse_pt: Option<(f32, f32)>,
    /// Pressure-plane egui textures (XY/XZ/YZ through the source).
    pressure_textures: [Option<egui::TextureHandle>; 3],
    /// GPU pressure-plane readback staging (padded rows).
    pressure_staging: Option<[wgpu::Buffer; 3]>,
    pressure_staging_grid: u32,
    /// In-flight pressure readback: receiver + grid it belongs to.
    /// Messages are (plane index, map succeeded).
    pressure_pending: Option<(Receiver<(usize, bool)>, u32)>,
    /// A pressure copy was encoded this frame; map after submit.
    pressure_copy_encoded: bool,
    /// Map results received so far for the pending readback.
    pressure_map_results: Vec<(usize, bool)>,
    /// Left-drag orbit / right-or-middle-drag pan in progress
    /// (started inside the 3D view).
    camera_dragging: bool,
    pan_dragging: bool,
    /// Per-listener CPU recording (GPU mode records on-device).
    acoustic_histories: Vec<HistoryBuffer>,
    acoustic_steps: u64,
    acoustic_sim_time: f64,
    acoustic_real_time: f64,
    pulse_pending: bool,
    prev_mouse_down: bool,
    freq_points: Vec<(f32, f32)>,
    analysis_done: bool,
    /// Per-listener ISO metrics from the last analysis.
    listener_analyses: Vec<ListenerAnalysis>,
    /// Spatial average of the listener metrics.
    avg_broadband: IrMetrics,
    avg_bands: Vec<BandMetrics>,

    // Fluid tracer particles (v0.5)
    particles_on: bool,
    particle_count: u32,
    particle_lifetime: f32,
    particle_color_speed: bool,
    particle_frame: u32,
    /// Particle set needs re-seeding (count change / re-enable).
    particles_reset: bool,

    // Practical-use state (v0.4): wall tools, project files, exports.
    wall_tool: WallTool,
    /// Grid position where a wall drag started (Line/Rect tools).
    drag_start: Option<(f32, f32)>,
    /// Last grid position seen during the current wall drag.
    drag_last: Option<(f32, f32)>,
    /// One-line status shown under the header (save/load/export results).
    status_msg: String,
    /// Listener signals captured by the last analysis (for exports).
    analysis_signals: Vec<Vec<f32>>,
    /// Stored A/B reference response curve (raw graph points).
    reference_points: Option<Vec<(f32, f32)>>,
    /// 1/3-octave smoothing toggle for the response graph.
    smoothing_on: bool,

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
    async fn new(window: Arc<winit::window::Window>, initial_mode: ComputeMode) -> Self {
        crate::log::log(&format!(
            "initial compute mode (CLI): {initial_mode:?} (--cpu forces CPU sims, --gpu prefers GPU, default Auto)"
        ));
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
            // Downlevel limits are the conservative base, raised only
            // where our shaders need more (notably storage buffers:
            // downlevel allows 4 per stage, acoustic binds 7) and
            // clamped to this adapter. See required_device_limits.
            let adapter_limits = adapter.limits();
            let required_limits = required_device_limits(&adapter_limits);
            crate::log::log(&format!(
                "request_device limits: adapter max_storage_buffers_per_shader_stage={} max_storage_buffer_binding_size={}; requesting {} and {}",
                adapter_limits.max_storage_buffers_per_shader_stage,
                adapter_limits.max_storage_buffer_binding_size,
                required_limits.max_storage_buffers_per_shader_stage,
                required_limits.max_storage_buffer_binding_size,
            ));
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
                        "device created on adapter {i}: name={:?} backend={:?} features={:?} limits.max_storage_buffers_per_shader_stage={} limits.max_buffer_size={} limits.max_storage_buffer_binding_size={} limits.max_compute_workgroup_storage_size={} limits.max_compute_invocations_per_workgroup={} limits.max_compute_workgroups_per_dimension={}",
                        info.name,
                        info.backend,
                        device.features(),
                        device.limits().max_storage_buffers_per_shader_stage,
                        device.limits().max_buffer_size,
                        device.limits().max_storage_buffer_binding_size,
                        device.limits().max_compute_workgroup_storage_size,
                        device.limits().max_compute_invocations_per_workgroup,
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
        let grid3d = 128u32;
        let cpu_acoustic3d = CpuAcoustic3dSim::new(grid3d);
        crate::log::log("CPU sims created");

        // GPU sims are fault-isolated: if the initial backend is CPU
        // (software adapter, or --cpu on the command line), skip GPU
        // sim creation entirely — it is done lazily on the first
        // switch to GPU/Auto. If GPU sim creation fails validation,
        // log it, remember the error for the panel, and continue
        // with the CPU solvers instead of crashing. This is also
        // the legacy-GPU path (e.g. Radeon HD 4850, which has no
        // Vulkan/DX12/GL4.3 compute): the window renders through
        // whatever adapter answered (GL or a software adapter)
        // while the simulations run on the CPU.
        if software_adapter {
            crate::log::log(
                "software rendering adapter chosen: GPU compute is unavailable on this adapter; \
                 simulations will run on the CPU solvers",
            );
        }
        let mut backend = match initial_mode {
            ComputeMode::Cpu => {
                crate::log::log(
                    "--cpu: GPU sim creation skipped; CPU sims with rendering via the chosen adapter",
                );
                Backend::Cpu
            }
            ComputeMode::Gpu => Backend::Gpu,
            ComputeMode::Auto => {
                if software_adapter {
                    Backend::Cpu
                } else {
                    Backend::Gpu
                }
            }
        };
        let mut wave: Option<WaveSim> = None;
        let mut fluid: Option<FluidSim> = None;
        let mut acoustic: Option<AcousticSim> = None;
        let mut gpu_errors: Vec<String> = Vec::new();
        if backend == Backend::Gpu {
            crate::log::log("GPU sim creation start (Wave)");
            crate::log::log("GPU sim creation start (Fluid)");
            crate::log::log("GPU sim creation start (Acoustic 2D)");
            let sims = create_gpu_sims(&device, grid, grid3d, false, &display_view).await;
            gpu_errors = sims.error_messages();
            wave = sims.wave;
            fluid = sims.fluid;
            acoustic = sims.acoustic;
            crate::log::log(&format!(
                "GPU sim creation done: wave={} fluid={} acoustic={} errors={:?}",
                wave.is_some(),
                fluid.is_some(),
                acoustic.is_some(),
                gpu_errors
            ));
            if wave.is_none() && fluid.is_none() && acoustic.is_none() && !gpu_errors.is_empty() {
                backend = Backend::Cpu;
                crate::log::log("all GPU sims unavailable; falling back to CPU backend");
            } else if !gpu_errors.is_empty() {
                crate::log::log(
                    "some GPU sims unavailable; only those modules will use CPU solvers",
                );
            }
        } else {
            crate::log::log("GPU sim creation skipped (initial backend is CPU)");
        }
        crate::log::log(&format!(
            "backend mode decided: mode={initial_mode:?} backend={backend:?} gpu_sims_active={}",
            backend == Backend::Gpu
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
            mode: initial_mode,
            backend,
            cpu_wave,
            cpu_fluid,
            cpu_acoustic,
            cpu_acoustic3d,
            cpu_rgba: Vec::new(),
            egui_ctx,
            egui_state,
            egui_renderer,
            render_pipeline,
            render_bind_group,
            view_uniform,
            display_texture,
            grid,
            display_size: grid,
            wave,
            fluid,
            acoustic,
            acoustic3d: None,
            gpu_errors,
            obstacles: vec![0.0; (grid * grid) as usize],
            obstacles_dirty: true,
            material_map: vec![0; (grid * grid) as usize],
            materials: material_presets(),
            selected_material: 0,
            outer_material: 0,
            materials_dirty: true,
            active_tab: PanelTab::Simulation,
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
            emitters: vec![Emitter::new(
                grid as f32 * 0.25,
                grid as f32 * 0.5,
                [1.0, 0.45, 0.15],
            )],
            selected_emitter: 0,
            fluid_sim_time: 0.0,
            acoustic_steps_last_frame: 0,
            wave_substeps: 1,
            fluid_substeps: 1,
            fluid_jacobi: crate::fluid::PRESSURE_ITERATIONS,
            vorticity_on: false,
            vorticity_strength: 2.0,
            room_width_m: 5.0,
            room_height_m: 5.0,
            acoustic_source: AcousticSource::Pulse,
            sine_freq_hz: 440.0,
            step_budget: 50,
            listeners: vec![(grid / 2, grid / 2)],
            acoustic_3d: false,
            grid3d,
            room_depth_m: 5.0,
            voxels: vec![0; (grid3d as usize) * (grid3d as usize) * (grid3d as usize)],
            voxels_dirty: true,
            face_materials: [0; 6],
            slice_plane: SlicePlane::Xy,
            slice_index: grid3d / 2,
            source3d: (grid3d as f32 * 0.25, grid3d as f32 * 0.5, grid3d as f32 * 0.5),
            listeners3d: vec![(grid3d / 2, grid3d / 2, grid3d / 2)],
            place_coord: grid3d / 2,
            slice_drawn: None,
            view3d_mode: true,
            camera3d: Camera::default(),
            show_walls3d: true,
            show_pressure3d: true,
            show_links3d: true,
            surface_cache: Vec::new(),
            surface_capped: false,
            surface_cache_grid: 0,
            box_depth_start_m: 0.0,
            box_depth_end_m: 5.0,
            box_full_depth: true,
            drag_marker: None,
            drag_marker_start: None,
            drag_shift_accum: 0.0,
            mouse_right_down: false,
            mouse_mid_down: false,
            shift_down: false,
            wheel_delta: 0.0,
            prev_mouse_pt: None,
            pressure_textures: [None, None, None],
            pressure_staging: None,
            pressure_staging_grid: 0,
            pressure_pending: None,
            pressure_copy_encoded: false,
            pressure_map_results: Vec::new(),
            camera_dragging: false,
            pan_dragging: false,
            acoustic_histories: vec![HistoryBuffer::new(HISTORY_CAP)],
            acoustic_steps: 0,
            acoustic_sim_time: 0.0,
            acoustic_real_time: 0.0,
            pulse_pending: false,
            prev_mouse_down: false,
            freq_points: Vec::new(),
            analysis_done: false,
            listener_analyses: Vec::new(),
            avg_broadband: IrMetrics::default(),
            avg_bands: Vec::new(),
            particles_on: true,
            particle_count: 10_000,
            particle_lifetime: 4.0,
            particle_color_speed: true,
            particle_frame: 0,
            particles_reset: true,
            wall_tool: WallTool::Point,
            drag_start: None,
            drag_last: None,
            status_msg: String::new(),
            analysis_signals: Vec::new(),
            reference_points: None,
            smoothing_on: true,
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

    /// Edge length the display texture must have right now: the 2D
    /// grid, or the 3D grid while the 3D acoustic mode is active.
    fn display_n(&self) -> u32 {
        if self.module == Module::Acoustic && self.acoustic_3d {
            self.grid3d
        } else {
            self.grid
        }
    }

    /// Recreate the display texture (at display_n), the render bind
    /// group, and the GPU sims against it. Called whenever the
    /// required display size changes (grid, grid3d, dimension or
    /// module switch into/out of 3D acoustics). Field state is not
    /// carried over, same as a grid rebuild.
    fn rebuild_display(&mut self) {
        let n = self.display_n();
        self.display_size = n;
        self.display_texture = create_display_texture(&self.device, n);
        let view = self.display_texture.create_view(&Default::default());
        // GPU sims are recreated unless CPU is explicitly selected.
        // Retrying after a grid/dimension change also lets a module
        // recover when creation failed only at the previous size
        // (for example a 256^3 allocation limit). A software adapter
        // in Auto mode stays on the CPU solvers without repeated
        // doomed creation attempts.
        self.wave = None;
        self.fluid = None;
        self.acoustic = None;
        self.acoustic3d = None;
        if self.mode != ComputeMode::Cpu
            && !(self.software_adapter && self.mode == ComputeMode::Auto)
        {
            crate::log::log(&format!("rebuild_display {n}: GPU sim creation start"));
            let sims = create_gpu_sims_blocking(
                &self.device,
                self.grid,
                self.grid3d,
                self.acoustic_3d,
                &view,
            );
            self.gpu_errors = sims.error_messages();
            self.wave = sims.wave;
            self.fluid = sims.fluid;
            self.acoustic = sims.acoustic;
            self.acoustic3d = sims.acoustic3d;
            crate::log::log(&format!(
                "rebuild_display {n}: GPU sim creation done: wave={} fluid={} acoustic={} acoustic3d={} errors={:?}",
                self.wave.is_some(),
                self.fluid.is_some(),
                self.acoustic.is_some(),
                self.acoustic3d.is_some(),
                self.gpu_errors
            ));
            if self.gpu_sims_any() {
                self.backend = Backend::Gpu;
                if !self.gpu_errors.is_empty() {
                    crate::log::log(
                        "rebuild_display: some GPU sims unavailable; only those modules will use CPU solvers",
                    );
                }
            } else {
                self.backend = Backend::Cpu;
                crate::log::log(
                    "rebuild_display: all GPU sims unavailable; falling back to CPU backend",
                );
            }
        }
        self.obstacles_dirty = true;
        self.materials_dirty = true;
        self.voxels_dirty = true;
        self.particles_reset = true;
        self.slice_drawn = None;
        self.cpu_rgba = Vec::new();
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
        self.reset_requested = true;
    }

    fn rebuild_grid(&mut self, grid: u32) {
        self.grid = grid;
        self.cpu_wave = CpuWaveSim::new(grid, grid);
        self.cpu_fluid = CpuFluidSim::new(grid, grid);
        self.cpu_acoustic = CpuAcousticSim::new(grid, grid);
        // Keep emitters inside the new grid (positions clamp;
        // settings are preserved across grid changes).
        for e in &mut self.emitters {
            e.x = e.x.clamp(0.0, grid as f32 - 1.0);
            e.y = e.y.clamp(0.0, grid as f32 - 1.0);
        }
        self.fluid_sim_time = 0.0;
        self.listeners = vec![(grid / 2, grid / 2)];
        self.acoustic_histories = vec![HistoryBuffer::new(HISTORY_CAP)];
        self.reset_acoustic_state();
        self.obstacles = vec![0.0; (grid * grid) as usize];
        self.material_map = vec![0; (grid * grid) as usize];
        self.probe_pos = (grid / 2, grid / 2);
        self.source_pos = (grid as f32 * 0.25, grid as f32 * 0.5);
        self.probe_history.clear();
        self.rebuild_display();
    }

    /// Reset the 3D geometry/placement state for the current
    /// grid3d (empty volume, centred source/listener/slice).
    fn reset_3d_state(&mut self) {
        let n = self.grid3d;
        self.cpu_acoustic3d = CpuAcoustic3dSim::new(n);
        self.voxels = vec![0; (n as usize) * (n as usize) * (n as usize)];
        self.voxels_dirty = true;
        self.materials_dirty = true;
        self.slice_index = n / 2;
        self.place_coord = n / 2;
        self.source3d = (n as f32 * 0.25, n as f32 * 0.5, n as f32 * 0.5);
        self.listeners3d = vec![(n / 2, n / 2, n / 2)];
        self.acoustic_histories = vec![HistoryBuffer::new(HISTORY_CAP)];
        self.reset_acoustic_state();
        self.reset_requested = true;
    }

    fn gpu_sims_any(&self) -> bool {
        self.wave.is_some()
            || self.fluid.is_some()
            || self.acoustic.is_some()
            || self.acoustic3d.is_some()
    }

    /// Whether the currently selected module has a GPU sim.
    /// GPU creation is fault-isolated per module, so this can be
    /// false for Acoustic while Wave/Fluid still run on the GPU.
    fn active_module_gpu_available(&self) -> bool {
        match self.module {
            Module::Wave => self.wave.is_some(),
            Module::Fluid => self.fluid.is_some(),
            Module::Acoustic => {
                if self.acoustic_3d {
                    self.acoustic3d.is_some()
                } else {
                    self.acoustic.is_some()
                }
            }
        }
    }

    /// Backend actually running the selected module. The global
    /// backend stays GPU when at least one module can use it;
    /// a module whose GPU creation failed reports CPU here.
    fn active_backend(&self) -> Backend {
        if self.backend == Backend::Gpu && self.active_module_gpu_available() {
            Backend::Gpu
        } else {
            Backend::Cpu
        }
    }

    /// Clear all acoustic run state (history, clocks, analysis).
    /// The stored A/B reference curve is kept on purpose: comparing a
    /// new run against it is the point of the feature.
    fn reset_acoustic_state(&mut self) {
        for h in &mut self.acoustic_histories {
            h.clear();
        }
        self.acoustic_steps = 0;
        self.acoustic_sim_time = 0.0;
        self.acoustic_real_time = 0.0;
        self.pulse_pending = false;
        self.freq_points.clear();
        self.analysis_done = false;
        self.analysis_signals.clear();
        self.listener_analyses.clear();
        self.avg_broadband = IrMetrics::default();
        self.avg_bands.clear();
    }

    /// Material table as (alpha_low, alpha_high) pairs for upload.
    fn material_table(&self) -> Vec<(f32, f32)> {
        self.materials
            .iter()
            .map(|m| (m.alpha_low(), m.alpha_high()))
            .collect()
    }

    /// Keep acoustic_histories parallel to the active listener
    /// list (2D or 3D) and probe_pos mirrored to listener 0.
    fn sync_listeners(&mut self) {
        let count = if self.acoustic_3d {
            self.listeners3d.len()
        } else {
            self.listeners.len()
        };
        while self.acoustic_histories.len() < count {
            self.acoustic_histories.push(HistoryBuffer::new(HISTORY_CAP));
        }
        self.acoustic_histories.truncate(count);
        if self.acoustic_3d {
            if let Some(&(x, y, _)) = self.listeners3d.first() {
                self.probe_pos = (x, y);
            }
        } else if let Some(&(x, y)) = self.listeners.first() {
            self.probe_pos = (x, y);
        }
    }

    /// Physical grid parameters for the current 2D acoustic settings.
    fn acoustic_grid(&self) -> crate::acoustic::AcousticGrid {
        acoustic_grid_params_rect(self.room_width_m, self.room_height_m, self.grid)
    }

    /// Physical grid parameters for the current 3D acoustic settings.
    fn acoustic_grid3d(&self) -> AcousticGrid3d {
        acoustic_grid_params_3d(
            self.room_width_m,
            self.room_depth_m,
            self.room_height_m,
            self.grid3d,
        )
    }

    /// (dt, sample_rate, f_max) of the active acoustic dimension —
    /// the timing the analysis and exports must use.
    fn acoustic_timing(&self) -> (f32, f32, f32) {
        if self.acoustic_3d {
            let g = self.acoustic_grid3d();
            (g.dt_s, g.sample_rate_hz, g.f_max_hz)
        } else {
            let g = self.acoustic_grid();
            (g.dt_s, g.sample_rate_hz, g.f_max_hz)
        }
    }

    /// "解析を実行" action: gather every listener's recorded
    /// signal (CPU histories, or GPU on-device histories read back
    /// on demand), then compute the energy-averaged FFT response
    /// and the ISO 3382 metrics per listener + spatial average.
    fn run_analysis(&mut self) {
        let (_dt, fs, f_max) = self.acoustic_timing();
        // Gather the recorded signals of the active dimension.
        let (signals, labels): (Vec<Vec<f32>>, Vec<String>) = if self.acoustic_3d {
            let labels: Vec<String> = self
                .listeners3d
                .iter()
                .map(|&(x, y, z)| format!("({x}, {y}, {z})"))
                .collect();
            let signals = if self.backend == Backend::Gpu && self.acoustic3d.is_some() {
                match self.acoustic3d.as_ref() {
                    Some(ac) => (0..self.listeners3d.len())
                        .map(|i| ac.read_history(&self.device, &self.queue, i, self.acoustic_steps))
                        .collect(),
                    None => Vec::new(),
                }
            } else {
                self.acoustic_histories.iter().map(|h| h.ordered()).collect()
            };
            (signals, labels)
        } else {
            let labels: Vec<String> = self
                .listeners
                .iter()
                .map(|&(x, y)| format!("({x}, {y})"))
                .collect();
            let signals = if self.backend == Backend::Gpu && self.acoustic.is_some() {
                match self.acoustic.as_ref() {
                    Some(ac) => (0..self.listeners.len())
                        .map(|i| ac.read_history(&self.device, &self.queue, i, self.acoustic_steps))
                        .collect(),
                    None => Vec::new(),
                }
            } else {
                self.acoustic_histories.iter().map(|h| h.ordered()).collect()
            };
            (signals, labels)
        };
        crate::log::log(&format!(
            "acoustic analysis: {} listener(s), {} samples at {fs:.1} Hz (3d={})",
            signals.len(),
            signals.first().map(|s| s.len()).unwrap_or(0),
            self.acoustic_3d
        ));
        self.analysis_signals = signals.clone();
        if signals.first().map(|s| s.len()).unwrap_or(0) < 64 {
            self.freq_points.clear();
            self.listener_analyses.clear();
            self.avg_broadband = IrMetrics::default();
            self.avg_bands.clear();
            self.analysis_done = true;
            return;
        }
        let refs: Vec<&[f32]> = signals.iter().map(|s| s.as_slice()).collect();
        self.freq_points = energy_average_response(&refs, fs, 20.0, f_max, 240);
        self.listener_analyses = signals
            .iter()
            .enumerate()
            .map(|(i, sig)| ListenerAnalysis {
                pos_label: labels.get(i).cloned().unwrap_or_default(),
                broadband: ir_metrics(sig, fs),
                bands: octave_metrics(sig, fs, f_max),
            })
            .collect();
        let broads: Vec<IrMetrics> = self.listener_analyses.iter().map(|a| a.broadband).collect();
        self.avg_broadband = average_metrics(&broads);
        let per_listener_bands: Vec<Vec<BandMetrics>> =
            self.listener_analyses.iter().map(|a| a.bands.clone()).collect();
        self.avg_bands = average_band_metrics(&per_listener_bands);
        self.analysis_done = true;
    }

    /// Response curve as currently displayed (1/3-octave smoothing
    /// applied when the toggle is on). Used by the graph and the CSV
    /// export so both always agree.
    fn display_points(&self, raw: &[(f32, f32)]) -> Vec<(f32, f32)> {
        if self.smoothing_on {
            smooth_third_octave(raw)
        } else {
            raw.to_vec()
        }
    }

    fn export_meta(&self) -> AnalysisMeta {
        if self.acoustic_3d {
            let g = self.acoustic_grid3d();
            // Face materials summary: "床: カーペット, ..." in face order.
            let faces: Vec<String> = FACE_NAMES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let m = self
                        .materials
                        .get(self.face_materials[i])
                        .map(|m| m.name.as_str())
                        .unwrap_or("?");
                    format!("{name}: {m}")
                })
                .collect();
            // Wall material usage summary over the voxel map.
            let mut counts = vec![0usize; self.materials.len()];
            for &v in &self.voxels {
                if v > 0 {
                    let id = (v - 1) as usize;
                    if id < counts.len() {
                        counts[id] += 1;
                    }
                }
            }
            let summary: Vec<String> = counts
                .iter()
                .enumerate()
                .filter(|(_, &c)| c > 0)
                .map(|(id, c)| format!("{}: {} voxels", self.materials[id].name, c))
                .collect();
            return AnalysisMeta {
                room_width_m: self.room_width_m,
                room_height_m: self.room_height_m,
                grid: self.grid3d,
                dx_m: g.dx_m,
                dy_m: g.dy_m,
                dt_s: g.dt_s,
                f_max_hz: g.f_max_hz,
                outer_material: String::new(),
                materials_summary: if summary.is_empty() {
                    "(no walls)".to_string()
                } else {
                    summary.join(", ")
                },
                source_cell: (self.source3d.0, self.source3d.1),
                listener_cells: self.listeners3d.iter().map(|&(x, y, _)| (x, y)).collect(),
                dimension_3d: true,
                room_depth_m: self.room_depth_m,
                dz_m: g.dz_m,
                face_materials: faces.join(", "),
                source_cell3d: self.source3d,
                listener_cells3d: self.listeners3d.clone(),
            };
        }
        let ag = self.acoustic_grid();
        let outer = self
            .materials
            .get(self.outer_material)
            .map(|m| {
                format!(
                    "{} (alpha 125..4k: {:.2}/{:.2}/{:.2}/{:.2}/{:.2}/{:.2})",
                    m.name, m.alpha[0], m.alpha[1], m.alpha[2], m.alpha[3], m.alpha[4], m.alpha[5]
                )
            })
            .unwrap_or_else(|| "?".to_string());
        // Wall material usage summary: name + painted cell count.
        let mut counts = vec![0usize; self.materials.len()];
        for (i, &obs) in self.obstacles.iter().enumerate() {
            if obs > 0.5 {
                let id = self.material_map.get(i).copied().unwrap_or(0) as usize;
                if id < counts.len() {
                    counts[id] += 1;
                }
            }
        }
        let summary: Vec<String> = counts
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 0)
            .map(|(id, c)| format!("{}: {} cells", self.materials[id].name, c))
            .collect();
        AnalysisMeta {
            room_width_m: self.room_width_m,
            room_height_m: self.room_height_m,
            grid: self.grid,
            dx_m: ag.dx_m,
            dy_m: ag.dy_m,
            dt_s: ag.dt_s,
            f_max_hz: ag.f_max_hz,
            outer_material: outer,
            materials_summary: if summary.is_empty() {
                "(no walls)".to_string()
            } else {
                summary.join(", ")
            },
            source_cell: self.source_pos,
            listener_cells: self.listeners.clone(),
            dimension_3d: false,
            room_depth_m: 0.0,
            dz_m: 0.0,
            face_materials: String::new(),
            source_cell3d: (0.0, 0.0, 0.0),
            listener_cells3d: Vec::new(),
        }
    }

    /// Listener exports (per listener + average) for the CSV.
    fn listener_exports(&self) -> (Vec<ListenerExport>, ListenerExport) {
        let listeners: Vec<ListenerExport> = self
            .listener_analyses
            .iter()
            .enumerate()
            .map(|(i, a)| ListenerExport {
                label: format!("L{}", i + 1),
                broadband: a.broadband,
                bands: a.bands.clone(),
            })
            .collect();
        let average = ListenerExport {
            label: "average".to_string(),
            broadband: self.avg_broadband,
            bands: self.avg_bands.clone(),
        };
        (listeners, average)
    }

    // --------------------------------------------------------------
    // Project save / load (v0.4)
    // --------------------------------------------------------------

    fn current_project(&self) -> ProjectFile {
        ProjectFile {
            version: crate::project::PROJECT_VERSION,
            module: match self.module {
                Module::Wave => "wave",
                Module::Fluid => "fluid",
                Module::Acoustic => "acoustic",
            }
            .to_string(),
            grid: self.grid,
            backend: match self.mode {
                ComputeMode::Auto => "auto",
                ComputeMode::Gpu => "gpu",
                ComputeMode::Cpu => "cpu",
            }
            .to_string(),
            quality: crate::project::QualityState {
                fluid_jacobi: self.fluid_jacobi,
                fluid_substeps: self.fluid_substeps,
                wave_substeps: self.wave_substeps,
                vorticity_on: self.vorticity_on,
                vorticity_strength: self.vorticity_strength,
            },
            wave: crate::project::WaveState {
                damping: self.wave_damping,
                speed: self.wave_speed,
                oscillator: self.oscillator,
                osc_freq: self.osc_freq,
                source_pos: [self.source_pos.0, self.source_pos.1],
                brush_radius: self.brush_radius,
            },
            fluid: crate::project::FluidState {
                dye_dissipation: self.dye_dissipation,
                vel_dissipation: self.vel_dissipation,
                splat_radius: self.splat_radius,
                particles_on: self.particles_on,
                particle_count: self.particle_count,
                particle_lifetime: self.particle_lifetime,
                particle_color_speed: self.particle_color_speed,
                emitters: self.emitters.clone(),
            },
            acoustic: crate::project::AcousticState {
                room_width_m: self.room_width_m,
                room_height_m: self.room_height_m,
                absorption: 0.0,
                source_mode: match self.acoustic_source {
                    AcousticSource::Pulse => "pulse",
                    AcousticSource::Sine => "sine",
                }
                .to_string(),
                sine_freq_hz: self.sine_freq_hz,
                step_budget: self.step_budget,
                source_pos: [self.source_pos.0, self.source_pos.1],
                listener_pos: self.listeners.first().map(|&(x, y)| [x, y]).unwrap_or([0, 0]),
                listeners: self.listeners.iter().map(|&(x, y)| [x, y]).collect(),
                materials: self
                    .materials
                    .iter()
                    .map(|m| MaterialState {
                        name: m.name.clone(),
                        alpha: m.alpha,
                    })
                    .collect(),
                outer_material: self.outer_material,
                material_map_b64: encode_material_map(&self.material_map),
                dimension: if self.acoustic_3d { "3d" } else { "2d" }.to_string(),
                room_depth_m: self.room_depth_m,
                grid3d: self.grid3d,
                voxels_rle_b64: encode_voxels(&self.voxels),
                face_materials: self.face_materials.to_vec(),
                source_pos3d: [self.source3d.0, self.source3d.1, self.source3d.2],
                listeners3d: self.listeners3d.iter().map(|&(x, y, z)| [x, y, z]).collect(),
                slice_plane: match self.slice_plane {
                    SlicePlane::Xy => "xy",
                    SlicePlane::Xz => "xz",
                    SlicePlane::Yz => "yz",
                }
                .to_string(),
                slice_index: self.slice_index,
            },
            obstacles_b64: encode_obstacles(&self.obstacles),
        }
    }

    fn apply_project(&mut self, p: &ProjectFile) {
        // Grid first: rebuild_grid resets obstacles and positions, so
        // everything else is applied after it.
        if p.grid != self.grid && [128u32, 256, 512, 1024].contains(&p.grid) {
            self.rebuild_grid(p.grid);
        }
        self.module = match p.module.as_str() {
            "fluid" => Module::Fluid,
            "acoustic" => Module::Acoustic,
            _ => Module::Wave,
        };
        self.fluid_jacobi = p.quality.fluid_jacobi;
        self.fluid_substeps = p.quality.fluid_substeps;
        self.wave_substeps = p.quality.wave_substeps;
        self.vorticity_on = p.quality.vorticity_on;
        self.vorticity_strength = p.quality.vorticity_strength;
        self.wave_damping = p.wave.damping;
        self.wave_speed = p.wave.speed;
        self.oscillator = p.wave.oscillator;
        self.osc_freq = p.wave.osc_freq;
        self.brush_radius = p.wave.brush_radius;
        self.dye_dissipation = p.fluid.dye_dissipation;
        self.vel_dissipation = p.fluid.vel_dissipation;
        self.splat_radius = p.fluid.splat_radius;
        self.particles_on = p.fluid.particles_on;
        self.particle_count = p.fluid.particle_count.clamp(1, crate::fluid::MAX_PARTICLES);
        self.particle_lifetime = p.fluid.particle_lifetime;
        self.particle_color_speed = p.fluid.particle_color_speed;
        self.particles_reset = true;
        // Emitters (v4; older files load with an empty list, which
        // becomes one disabled default emitter so the UI always
        // has a slot to edit).
        self.emitters = p.fluid.emitters.clone();
        self.emitters.truncate(MAX_EMITTERS);
        if self.emitters.is_empty() {
            let mut e = Emitter::new(
                self.grid as f32 * 0.25,
                self.grid as f32 * 0.5,
                [1.0, 0.45, 0.15],
            );
            e.enabled = false;
            self.emitters = vec![e];
        }
        for e in &mut self.emitters {
            e.x = e.x.clamp(0.0, self.grid as f32 - 1.0);
            e.y = e.y.clamp(0.0, self.grid as f32 - 1.0);
        }
        self.selected_emitter = 0;
        self.fluid_sim_time = 0.0;
        self.room_width_m = p.acoustic.room_width_m;
        self.room_height_m = p.acoustic.room_height_m;
        self.acoustic_source = if p.acoustic.source_mode == "sine" {
            AcousticSource::Sine
        } else {
            AcousticSource::Pulse
        };
        self.sine_freq_hz = p.acoustic.sine_freq_hz;
        self.step_budget = p.acoustic.step_budget;
        // Materials (v2; v1 files arrive already migrated).
        if !p.acoustic.materials.is_empty() {
            self.materials = p
                .acoustic
                .materials
                .iter()
                .map(|m| Material {
                    name: m.name.clone(),
                    alpha: m.alpha,
                })
                .collect();
            self.outer_material = p
                .acoustic
                .outer_material
                .min(self.materials.len() - 1);
            self.selected_material = self.selected_material.min(self.materials.len() - 1);
        }
        // Positions: the app shares one source position; the acoustic
        // state's copy wins when the acoustic module is active.
        self.source_pos = if self.module == Module::Acoustic {
            (p.acoustic.source_pos[0], p.acoustic.source_pos[1])
        } else {
            (p.wave.source_pos[0], p.wave.source_pos[1])
        };
        self.listeners = p
            .acoustic
            .listeners
            .iter()
            .map(|&[x, y]| (x.min(self.grid - 1), y.min(self.grid - 1)))
            .collect();
        if self.listeners.is_empty() {
            self.listeners = vec![(self.grid / 2, self.grid / 2)];
        }
        self.sync_listeners();
        self.obstacles = p.obstacles();
        self.obstacles_dirty = true;
        let map = p.material_map();
        if map.len() == self.material_map.len() {
            self.material_map = map;
        }
        self.materials_dirty = true;
        // 3D state (v3; v1/v2 files arrive as dimension "2d").
        self.acoustic_3d = p.acoustic.dimension == "3d";
        self.room_depth_m = p.acoustic.room_depth_m;
        if GRID3D_SIZES.contains(&p.acoustic.grid3d) && p.acoustic.grid3d != self.grid3d {
            self.grid3d = p.acoustic.grid3d;
            self.cpu_acoustic3d = CpuAcoustic3dSim::new(self.grid3d);
        }
        let n3 = self.grid3d;
        let voxels = p.voxels().unwrap_or_default();
        if voxels.len() == (n3 as usize) * (n3 as usize) * (n3 as usize) {
            self.voxels = voxels;
        } else {
            self.voxels = vec![0; (n3 as usize) * (n3 as usize) * (n3 as usize)];
        }
        self.voxels_dirty = true;
        if p.acoustic.face_materials.len() == 6 {
            let last = self.materials.len().saturating_sub(1);
            for (i, &f) in p.acoustic.face_materials.iter().enumerate() {
                self.face_materials[i] = f.min(last);
            }
        }
        self.source3d = (
            p.acoustic.source_pos3d[0].clamp(0.0, n3 as f32 - 1.0),
            p.acoustic.source_pos3d[1].clamp(0.0, n3 as f32 - 1.0),
            p.acoustic.source_pos3d[2].clamp(0.0, n3 as f32 - 1.0),
        );
        self.listeners3d = p
            .acoustic
            .listeners3d
            .iter()
            .map(|&[x, y, z]| (x.min(n3 - 1), y.min(n3 - 1), z.min(n3 - 1)))
            .collect();
        if self.listeners3d.is_empty() {
            self.listeners3d = vec![(n3 / 2, n3 / 2, n3 / 2)];
        }
        self.slice_plane = match p.acoustic.slice_plane.as_str() {
            "xz" => SlicePlane::Xz,
            "yz" => SlicePlane::Yz,
            _ => SlicePlane::Xy,
        };
        self.slice_index = p.acoustic.slice_index.min(n3 - 1);
        self.place_coord = self.slice_index;
        self.sync_listeners();
        let mode = match p.backend.as_str() {
            "gpu" => ComputeMode::Gpu,
            "cpu" => ComputeMode::Cpu,
            _ => ComputeMode::Auto,
        };
        if mode != self.mode {
            self.apply_mode(mode);
        }
        if self.acoustic_3d
            && self.acoustic3d.is_none()
            && self.mode != ComputeMode::Cpu
            && !(self.software_adapter && self.mode == ComputeMode::Auto)
        {
            // The display size may already match grid3d, in which
            // case the frame loop would not rebuild and the 3D GPU
            // sim would never be attempted.
            self.rebuild_display();
        }
        self.reset_requested = true;
        self.status_msg = "プロジェクトを読み込みました".to_string();
        crate::log::log(&format!(
            "project loaded: module={} grid={} backend={}",
            p.module, p.grid, p.backend
        ));
    }

    fn save_project_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("プロジェクト JSON", &["json"])
            .set_file_name("project.json")
            .save_file()
        else {
            return;
        };
        match self.current_project().to_json() {
            Ok(json) => match std::fs::write(&path, json) {
                Ok(()) => {
                    self.status_msg = format!("保存しました: {}", path.display());
                    crate::log::log(&format!("project saved: {}", path.display()));
                }
                Err(e) => self.status_msg = format!("保存に失敗しました: {e}"),
            },
            Err(e) => self.status_msg = e,
        }
    }

    fn load_project_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("プロジェクト JSON", &["json"])
            .pick_file()
        else {
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => match ProjectFile::from_json(&text) {
                Ok(p) => self.apply_project(&p),
                Err(e) => self.status_msg = e,
            },
            Err(e) => self.status_msg = format!("ファイルを開けません: {e}"),
        }
    }

    // --------------------------------------------------------------
    // Exports (v0.4)
    // --------------------------------------------------------------

    fn export_response_csv_dialog(&mut self) {
        if self.freq_points.is_empty() {
            self.status_msg = "先に「解析を実行」を実行してください".to_string();
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .add_filter("CSV", &["csv"])
            .set_file_name("frequency_response.csv")
            .save_file()
        else {
            return;
        };
        let points = self.display_points(&self.freq_points);
        let reference = self
            .reference_points
            .as_deref()
            .map(|r| self.display_points(r));
        let (listeners, average) = self.listener_exports();
        let csv = response_csv(
            &self.export_meta(),
            &points,
            reference.as_deref(),
            &listeners,
            &average,
        );
        match std::fs::write(&path, csv) {
            Ok(()) => self.status_msg = format!("応答CSVを書き出しました: {}", path.display()),
            Err(e) => self.status_msg = format!("書き出しに失敗しました: {e}"),
        }
    }

    fn export_waveform_wav_dialog(&mut self) {
        if self.analysis_signals.is_empty() {
            self.status_msg = "書き出す波形がありません（先に解析を実行してください）".to_string();
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .add_filter("WAV", &["wav"])
            .set_file_name("listener.wav")
            .save_file()
        else {
            return;
        };
        let fs = self.acoustic_timing().1;
        let refs: Vec<&[f32]> = self.analysis_signals.iter().map(|s| s.as_slice()).collect();
        match write_wav_multi(&path, &refs, fs) {
            Ok(()) => {
                self.status_msg = format!(
                    "波形WAVを書き出しました ({} ch, {} サンプル, {:.0} Hz): {}",
                    refs.len(),
                    self.analysis_signals.first().map(|s| s.len()).unwrap_or(0),
                    fs,
                    path.display()
                )
            }
            Err(e) => self.status_msg = e,
        }
    }

    fn export_waveform_csv_dialog(&mut self) {
        if self.analysis_signals.is_empty() {
            self.status_msg = "書き出す波形がありません（先に解析を実行してください）".to_string();
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .add_filter("CSV", &["csv"])
            .set_file_name("listener_waveform.csv")
            .save_file()
        else {
            return;
        };
        let refs: Vec<&[f32]> = self.analysis_signals.iter().map(|s| s.as_slice()).collect();
        let csv = waveform_csv_multi(&refs, self.acoustic_timing().0);
        match std::fs::write(&path, csv) {
            Ok(()) => self.status_msg = format!("波形CSVを書き出しました: {}", path.display()),
            Err(e) => self.status_msg = format!("書き出しに失敗しました: {e}"),
        }
    }

    /// Save the current sim display as PNG. Route: read back the
    /// display texture (the exact RGBA image the shaders / CPU upload
    /// produced for the screen) into a staging buffer and encode it.
    fn save_png_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG 画像", &["png"])
            .set_file_name("sim.png")
            .save_file()
        else {
            return;
        };
        match self.capture_display_rgba() {
            Some(rgba) => match write_png(&path, &rgba, self.display_size, self.display_size) {
                Ok(()) => self.status_msg = format!("PNGを保存しました: {}", path.display()),
                Err(e) => self.status_msg = e,
            },
            None => self.status_msg = "PNG保存に失敗しました（表示バッファを取得できません）".to_string(),
        }
    }

    /// Copy the display texture into a CPU RGBA buffer (padding of the
    /// wgpu row pitch stripped). Blocks on the map; user-triggered only.
    fn capture_display_rgba(&self) -> Option<Vec<u8>> {
        let g = self.display_size;
        let row_bytes = g * 4;
        // wgpu requires bytes_per_row to be a multiple of 256.
        let padded_row = row_bytes.div_ceil(256) * 256;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png staging"),
            size: (padded_row * g) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("png readback"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.display_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(g),
                },
            },
            wgpu::Extent3d {
                width: g,
                height: g,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);
        if rx.recv().map(|r| r.is_err()).unwrap_or(true) {
            return None;
        }
        let rgba = {
            let data = staging.slice(..).get_mapped_range();
            if padded_row == row_bytes {
                data.to_vec()
            } else {
                let mut out = Vec::with_capacity((row_bytes * g) as usize);
                for y in 0..g as usize {
                    let start = y * padded_row as usize;
                    out.extend_from_slice(&data[start..start + row_bytes as usize]);
                }
                out
            }
        };
        staging.unmap();
        Some(rgba)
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
        if mode == ComputeMode::Cpu || (mode == ComputeMode::Auto && self.software_adapter) {
            self.gpu_errors.clear();
        }
        // Lazy GPU sim creation: in a CPU-fallback session the GPU sims do
        // not exist yet. Create them now. Creation is fault-isolated per
        // module: successful modules use GPU, failed ones use CPU.
        if backend == Backend::Gpu
            && (self.wave.is_none()
                || self.fluid.is_none()
                || self.acoustic.is_none()
                || (self.acoustic_3d && self.acoustic3d.is_none()))
        {
            crate::log::log("apply_mode: lazy GPU sim creation start");
            let view = self.display_texture.create_view(&Default::default());
            let sims = create_gpu_sims_blocking(
                &self.device,
                self.grid,
                self.grid3d,
                self.acoustic_3d,
                &view,
            );
            if sims.wave.is_some() {
                self.wave = sims.wave;
            }
            if sims.fluid.is_some() {
                self.fluid = sims.fluid;
            }
            if sims.acoustic.is_some() {
                self.acoustic = sims.acoustic;
            }
            if sims.acoustic3d.is_some() {
                self.acoustic3d = sims.acoustic3d;
            }
            // Keep only failures for modules that are still missing
            // after merging. A retained sim from an earlier creation
            // must not be reported as a CPU fallback.
            self.gpu_errors = sims
                .errors
                .iter()
                .filter(|e| match e.module {
                    GpuModule::Wave => self.wave.is_none(),
                    GpuModule::Fluid => self.fluid.is_none(),
                    GpuModule::Acoustic2d => self.acoustic.is_none(),
                    GpuModule::Acoustic3d => self.acoustic3d.is_none(),
                })
                .map(|e| e.message.clone())
                .collect();
            crate::log::log(&format!(
                "apply_mode: lazy GPU sim creation done: wave={} fluid={} acoustic={} acoustic3d={} errors={:?}",
                self.wave.is_some(),
                self.fluid.is_some(),
                self.acoustic.is_some(),
                self.acoustic3d.is_some(),
                self.gpu_errors
            ));
            // Fresh GPU sims need the current obstacles/materials.
            self.obstacles_dirty = true;
            self.materials_dirty = true;
            self.voxels_dirty = true;
            self.particles_reset = true;
            if !self.gpu_sims_any() {
                backend = Backend::Cpu;
            }
        } else if backend == Backend::Gpu
            && self.wave.is_some()
            && self.fluid.is_some()
            && self.acoustic.is_some()
            && (!self.acoustic_3d || self.acoustic3d.is_some())
        {
            self.gpu_errors.clear();
        }
        if backend != self.backend {
            self.backend = backend;
            self.cpu_wave.clear();
            self.cpu_fluid.clear();
            self.cpu_acoustic.clear();
            self.cpu_acoustic3d.clear();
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
            Module::Fluid => self
                .cpu_fluid
                .render_rgba(&mut self.cpu_rgba, self.particles_on, self.particle_color_speed),
            Module::Acoustic => {
                if self.acoustic_3d {
                    self.cpu_acoustic3d.render_slice_rgba(
                        self.slice_plane,
                        self.slice_index,
                        &mut self.cpu_rgba,
                    );
                } else {
                    self.cpu_acoustic.render_rgba(&mut self.cpu_rgba);
                }
            }
        }
        let n = self.display_size;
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
                bytes_per_row: Some(4 * n),
                rows_per_image: Some(n),
            },
            wgpu::Extent3d {
                width: n,
                height: n,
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

    /// Map physical mouse position to display-grid coordinates, or
    /// None if over panel. In 3D acoustic mode these are slice
    /// (u, v) coordinates on the current slice plane.
    fn mouse_to_grid(&self, window: &winit::window::Window) -> Option<(f32, f32)> {
        let scale = window.scale_factor() as f32;
        let panel_px = PANEL_WIDTH_POINTS * scale;
        let (mx, my) = (self.mouse_pos.0 as f32, self.mouse_pos.1 as f32);
        let w = self.config.width as f32;
        let h = self.config.height as f32;
        if mx < panel_px || mx >= w || my < 0.0 || my >= h {
            return None;
        }
        let n = self.display_n() as f32;
        let gx = (mx - panel_px) / (w - panel_px) * (n - 1.0);
        let gy = my / h * (n - 1.0);
        Some((gx, gy))
    }

    /// CPU-side obstacle rasterisation bookkeeping. Painting a
    /// wall also assigns the currently selected material to those
    /// cells; erasing clears both (v0.5).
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
                    let i = (y * n + x) as usize;
                    self.obstacles[i] = value;
                    self.material_map[i] = if value > 0.5 {
                        self.selected_material as u8
                    } else {
                        0
                    };
                }
            }
        }
        self.obstacles_dirty = true;
        self.materials_dirty = true;
    }

    /// Stamp brush discs along the segment (x0,y0)->(x1,y1) (Line tool).
    fn rasterise_segment(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, value: f32) {
        let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        let step = (self.brush_radius * 0.5).max(0.5);
        let steps = (dist / step).ceil() as u32;
        for i in 0..=steps {
            let t = if steps == 0 {
                0.0
            } else {
                i as f32 / steps as f32
            };
            self.rasterise_obstacle(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, value);
        }
    }

    /// Stamp the outline (frame) of the axis-aligned rectangle between
    /// two drag corners (Rect tool).
    fn rasterise_rect_outline(&mut self, a: (f32, f32), b: (f32, f32), value: f32) {
        let (x0, y0) = a;
        let (x1, y1) = b;
        self.rasterise_segment(x0, y0, x1, y0, value);
        self.rasterise_segment(x1, y0, x1, y1, value);
        self.rasterise_segment(x1, y1, x0, y1, value);
        self.rasterise_segment(x0, y1, x0, y0, value);
    }

    /// 3D wall painting on the current slice (v0.6): stamp a disc
    /// in slice (u, v) coordinates at slice_index. Painting assigns
    /// the selected material (stored as material id + 1); erasing
    /// clears to air.
    fn rasterise_voxel(&mut self, gu: f32, gv: f32, value: f32) {
        let r = self.brush_radius;
        let n = self.grid3d as i32;
        let u0 = (gu - r).floor() as i32;
        let u1 = (gu + r).ceil() as i32;
        let v0 = (gv - r).floor() as i32;
        let v1 = (gv + r).ceil() as i32;
        let byte = if value > 0.5 {
            self.selected_material as u8 + 1
        } else {
            0
        };
        for v in v0..=v1 {
            for u in u0..=u1 {
                if u < 0 || v < 0 || u >= n || v >= n {
                    continue;
                }
                let du = u as f32 - gu;
                let dv = v as f32 - gv;
                if du * du + dv * dv <= r * r {
                    let (x, y, z) = self
                        .slice_plane
                        .to_xyz(u as u32, v as u32, self.slice_index);
                    let i = voxel_index(self.grid3d, x, y, z);
                    self.voxels[i] = byte;
                }
            }
        }
        self.voxels_dirty = true;
    }

    /// Stamp voxel discs along a slice-space segment (Line tool, 3D).
    fn rasterise_voxel_segment(&mut self, u0: f32, v0: f32, u1: f32, v1: f32, value: f32) {
        let dist = ((u1 - u0).powi(2) + (v1 - v0).powi(2)).sqrt();
        let step = (self.brush_radius * 0.5).max(0.5);
        let steps = (dist / step).ceil() as u32;
        for i in 0..=steps {
            let t = if steps == 0 {
                0.0
            } else {
                i as f32 / steps as f32
            };
            self.rasterise_voxel(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t, value);
        }
    }

    /// Stamp a rectangle outline in slice space (Rect tool, 3D).
    fn rasterise_voxel_rect_outline(&mut self, a: (f32, f32), b: (f32, f32), value: f32) {
        let (u0, v0) = a;
        let (u1, v1) = b;
        self.rasterise_voxel_segment(u0, v0, u1, v0, value);
        self.rasterise_voxel_segment(u1, v0, u1, v1, value);
        self.rasterise_voxel_segment(u1, v1, u0, v1, value);
        self.rasterise_voxel_segment(u0, v1, u0, v0, value);
    }

    /// "2D配置を押し出す": resample the 2D obstacle layout onto
    /// the 3D XY plane (nearest neighbour) and extrude it through
    /// the full height (z), keeping each wall's 2D material.
    fn extrude_2d_to_3d(&mut self) {
        let n = self.grid3d;
        let g = self.grid;
        for y in 0..n {
            let sy = (y * g / n).min(g - 1);
            for x in 0..n {
                let sx = (x * g / n).min(g - 1);
                let si = (sy * g + sx) as usize;
                if self.obstacles[si] > 0.5 {
                    let byte = self.material_map[si] + 1;
                    for z in 0..n {
                        let i = voxel_index(n, x, y, z);
                        self.voxels[i] = byte;
                    }
                }
            }
        }
        self.voxels_dirty = true;
        self.status_msg = "2Dの壁配置を3Dに押し出しました".to_string();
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

    // ------------------------------------------------------------------
    // 3D view + intuitive editing (v0.8)
    // ------------------------------------------------------------------

    /// Room dimensions (width x, depth y, height z) in metres.
    fn room_dims(&self) -> Vec3 {
        [self.room_width_m, self.room_depth_m, self.room_height_m]
    }

    fn in_acoustic_3d(&self) -> bool {
        self.module == Module::Acoustic && self.acoustic_3d
    }

    /// Central sim-view rectangle in egui points: (min, size).
    fn central_rect_pt(&self, window: &winit::window::Window) -> ([f32; 2], [f32; 2]) {
        let scale = window.scale_factor() as f32;
        let win_w = self.config.width as f32 / scale;
        let win_h = self.config.height as f32 / scale;
        (
            [PANEL_WIDTH_POINTS, 0.0],
            [(win_w - PANEL_WIDTH_POINTS).max(1.0), win_h.max(1.0)],
        )
    }

    /// Mouse position in egui points.
    fn mouse_pt(&self, window: &winit::window::Window) -> (f32, f32) {
        let scale = window.scale_factor() as f32;
        (
            self.mouse_pos.0 as f32 / scale,
            self.mouse_pos.1 as f32 / scale,
        )
    }

    fn projector(&self, window: &winit::window::Window) -> Projector {
        let (min, size) = self.central_rect_pt(window);
        Projector::new(self.camera3d, self.room_dims(), min, size)
    }

    /// Marker position in fractional cell coordinates.
    fn marker_cell(&self, id: MarkerId) -> (f32, f32, f32) {
        match id {
            MarkerId::Source => self.source3d,
            MarkerId::Listener(i) => self
                .listeners3d
                .get(i)
                .map(|&(x, y, z)| (x as f32, y as f32, z as f32))
                .unwrap_or((0.0, 0.0, 0.0)),
        }
    }

    /// Move a marker to fractional cell coordinates (clamped).
    /// Listeners round to whole cells and re-sync the recording
    /// bookkeeping; the recording reset itself happens on drag
    /// release (see finish_marker_drag).
    fn set_marker_cell(&mut self, id: MarkerId, cell: (f32, f32, f32)) {
        let max = self.grid3d as f32 - 1.0;
        let cell = (
            cell.0.clamp(0.0, max),
            cell.1.clamp(0.0, max),
            cell.2.clamp(0.0, max),
        );
        match id {
            MarkerId::Source => self.source3d = cell,
            MarkerId::Listener(i) => {
                if let Some(l) = self.listeners3d.get_mut(i) {
                    *l = (
                        cell.0.round() as u32,
                        cell.1.round() as u32,
                        cell.2.round() as u32,
                    );
                }
                self.sync_listeners();
            }
        }
        let m = cell_centre_m(cell, self.room_dims(), self.grid3d);
        let label = match id {
            MarkerId::Source => "S".to_string(),
            MarkerId::Listener(i) => format!("L{}", i + 1),
        };
        self.status_msg = format!(
            "{label}: x {:.2} m / y {:.2} m / z {:.2} m",
            m[0], m[1], m[2]
        );
    }

    fn marker_ids(&self) -> Vec<MarkerId> {
        let mut ids = vec![MarkerId::Source];
        for i in 0..self.listeners3d.len() {
            ids.push(MarkerId::Listener(i));
        }
        ids
    }

    /// Screen position (points) of a marker in the slice view, or
    /// None when it is more than 2 cells from the slice plane
    /// (matching where markers are drawn).
    fn slice_marker_pt(
        &self,
        window: &winit::window::Window,
        id: MarkerId,
    ) -> Option<(f32, f32)> {
        let cell = self.marker_cell(id);
        let (u, v, w) = self.slice_plane.from_xyz(
            cell.0.round() as u32,
            cell.1.round() as u32,
            cell.2.round() as u32,
        );
        if (w as i32 - self.slice_index as i32).abs() > 2 {
            return None;
        }
        let (min, size) = self.central_rect_pt(window);
        let dn = self.grid3d as f32;
        Some((
            min[0] + (u as f32 + 0.5) / dn * size[0],
            min[1] + (v as f32 + 0.5) / dn * size[1],
        ))
    }

    /// Marker within grab range (14 pt) of the mouse, slice view.
    fn hit_marker_slice(&self, window: &winit::window::Window) -> Option<MarkerId> {
        let (mx, my) = self.mouse_pt(window);
        self.marker_ids().into_iter().find(|&id| {
            self.slice_marker_pt(window, id)
                .map(|(x, y)| (x - mx).hypot(y - my) <= 14.0)
                .unwrap_or(false)
        })
    }

    /// Marker within grab range (14 pt) of the mouse, 3D view.
    /// Nearest marker wins when several overlap.
    fn hit_marker_3d(&self, window: &winit::window::Window) -> Option<MarkerId> {
        let (mx, my) = self.mouse_pt(window);
        let proj = self.projector(window);
        let mut best: Option<(MarkerId, f32)> = None;
        for id in self.marker_ids() {
            let m = cell_centre_m(self.marker_cell(id), self.room_dims(), self.grid3d);
            let (s, _) = proj.project(m);
            let d = (s[0] - mx).hypot(s[1] - my);
            if d <= 14.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((id, d));
            }
        }
        best.map(|(id, _)| id)
    }

    fn begin_marker_drag(&mut self, id: MarkerId) {
        self.drag_marker = Some(id);
        let cell = self.marker_cell(id);
        self.drag_marker_start = Some((
            cell.0.round() as u32,
            cell.1.round() as u32,
            cell.2.round() as u32,
        ));
        self.drag_shift_accum = 0.0;
    }

    /// End a marker drag. Moving a listener invalidates the
    /// recording, so the run resets (same semantics as adding or
    /// removing a listener).
    fn finish_marker_drag(&mut self) {
        if let Some(MarkerId::Listener(i)) = self.drag_marker {
            let cell = self.marker_cell(MarkerId::Listener(i));
            let now = (
                cell.0.round() as u32,
                cell.1.round() as u32,
                cell.2.round() as u32,
            );
            if self.drag_marker_start != Some(now) {
                self.sync_listeners();
                self.reset_requested = true;
                self.status_msg =
                    format!("リスナー {} を移動しました（記録はリセットされます）", i + 1);
            }
        }
        self.drag_marker = None;
        self.drag_marker_start = None;
        self.drag_shift_accum = 0.0;
    }

    /// Out-of-plane cell range for the box tool, from the depth
    /// sliders (metres along the slice out-of-plane axis).
    fn box_depth_cells(&self) -> (i32, i32) {
        let n = self.grid3d as i32;
        if self.box_full_depth {
            return (0, n - 1);
        }
        let dims = self.room_dims();
        let axis_len = match self.slice_plane {
            SlicePlane::Xy => dims[2],
            SlicePlane::Xz => dims[1],
            SlicePlane::Yz => dims[0],
        }
        .max(0.1);
        let to_cell = |m: f32| (m / axis_len * n as f32).floor() as i32;
        let a = to_cell(self.box_depth_start_m).clamp(0, n - 1);
        let b = (to_cell(self.box_depth_end_m)).clamp(0, n - 1);
        (a.min(b), a.max(b))
    }

    /// Commit a box-tool drag: slice rectangle (u, v) corners plus
    /// the depth range, filled with the selected material or cleared.
    fn commit_box(&mut self, a: (f32, f32), b: (f32, f32), place: bool) {
        let n = self.grid3d as i32;
        let clamp_uv = |v: f32| (v.round() as i32).clamp(0, n - 1);
        let (u0, u1) = (clamp_uv(a.0.min(b.0)), clamp_uv(a.0.max(b.0)));
        let (v0, v1) = (clamp_uv(a.1.min(b.1)), clamp_uv(a.1.max(b.1)));
        let (w0, w1) = self.box_depth_cells();
        let c0 = self
            .slice_plane
            .to_xyz(u0 as u32, v0 as u32, w0 as u32);
        let c1 = self
            .slice_plane
            .to_xyz(u1 as u32, v1 as u32, w1 as u32);
        let byte = if place {
            self.selected_material as u8 + 1
        } else {
            0
        };
        let changed = apply_box(
            &mut self.voxels,
            self.grid3d,
            (c0.0 as i32, c0.1 as i32, c0.2 as i32),
            (c1.0 as i32, c1.1 as i32, c1.2 as i32),
            byte,
        );
        self.voxels_dirty = true;
        self.status_msg = if place {
            format!("箱を置きました（{changed} ボクセル）")
        } else {
            format!("箱を消しました（{changed} ボクセル）")
        };
    }

    /// Central-view input for 3D acoustics (v0.8): camera orbit /
    /// zoom / pan, marker dragging, box tool. Returns true when the
    /// input was consumed and the legacy brush handling must skip
    /// this frame.
    fn handle_central_input(
        &mut self,
        window: &winit::window::Window,
        grid_pos: Option<(f32, f32)>,
    ) -> bool {
        if !self.in_acoustic_3d() {
            self.wheel_delta = 0.0;
            self.prev_mouse_pt = Some(self.mouse_pt(window));
            return false;
        }
        let mouse = self.mouse_pt(window);
        let (rect_min, rect_size) = self.central_rect_pt(window);
        let in_central = mouse.0 >= rect_min[0]
            && mouse.0 < rect_min[0] + rect_size[0]
            && mouse.1 >= rect_min[1]
            && mouse.1 < rect_min[1] + rect_size[1];
        let delta = self
            .prev_mouse_pt
            .map(|p| (mouse.0 - p.0, mouse.1 - p.1))
            .unwrap_or((0.0, 0.0));
        let click_edge = self.mouse_down && !self.prev_mouse_down;
        let release_edge = !self.mouse_down && self.prev_mouse_down;
        let mut consumed = false;

        if self.view3d_mode {
            // Wheel zoom over the 3D view.
            if in_central && self.wheel_delta != 0.0 {
                self.camera3d.zoom_by((self.wheel_delta * 0.12).exp());
                consumed = true;
            }
            if click_edge && in_central {
                if let Some(id) = self.hit_marker_3d(window) {
                    self.begin_marker_drag(id);
                    consumed = true;
                } else if self.brush == Brush::Probe {
                    self.status_msg =
                        "リスナー追加はスライス表示でクリックしてください".to_string();
                    consumed = true;
                    self.camera_dragging = true;
                } else {
                    // Empty space: orbit. An Inject click fires
                    // the pulse at the current source position
                    // (legacy slice placement must not teleport
                    // the source while orbiting).
                    self.camera_dragging = true;
                    if self.brush == Brush::Inject
                        && self.acoustic_source == AcousticSource::Pulse
                    {
                        self.pulse_pending = true;
                    }
                    consumed = true;
                }
            }
            if (self.mouse_right_down || self.mouse_mid_down) && in_central {
                self.pan_dragging = true;
            }
            if self.pan_dragging {
                if self.mouse_right_down || self.mouse_mid_down {
                    self.camera3d.pan[0] += delta.0;
                    self.camera3d.pan[1] += delta.1;
                    consumed = true;
                } else {
                    self.pan_dragging = false;
                }
            }
            if self.drag_marker.is_some() && self.mouse_down {
                consumed = true;
                if let Some(id) = self.drag_marker {
                    let proj = self.projector(window);
                    let cell = self.marker_cell(id);
                    let m = cell_centre_m(cell, self.room_dims(), self.grid3d);
                    let hit = if self.shift_down {
                        // Vertical movement: plane through the
                        // marker facing the camera.
                        let fwd = self.camera3d.forward();
                        proj.unproject_to_plane([mouse.0, mouse.1], m, [fwd[0], fwd[1], 0.0])
                    } else {
                        // Horizontal movement at the marker height.
                        proj.unproject_to_plane([mouse.0, mouse.1], m, [0.0, 0.0, 1.0])
                    };
                    if let Some(hit) = hit {
                        let mut new_cell =
                            metres_to_cell(hit, self.room_dims(), self.grid3d);
                        if self.shift_down {
                            new_cell.0 = cell.0;
                            new_cell.1 = cell.1;
                        } else {
                            new_cell.2 = cell.2;
                        }
                        self.set_marker_cell(id, new_cell);
                    }
                }
            } else if self.camera_dragging && self.mouse_down {
                self.camera3d.orbit(delta.0, delta.1);
                consumed = true;
            }
            if release_edge {
                if self.drag_marker.is_some() {
                    self.finish_marker_drag();
                    consumed = true;
                }
                self.camera_dragging = false;
            }
        } else {
            // ---- Slice view ----
            let box_tool = match self.wall_tool {
                WallTool::BoxPlace => Some(true),
                WallTool::BoxErase => Some(false),
                _ => None,
            };
            if let Some(place) = box_tool {
                if click_edge && in_central {
                    self.drag_start = grid_pos;
                    self.drag_last = grid_pos;
                    consumed = true;
                }
                if self.mouse_down && self.drag_start.is_some() {
                    if grid_pos.is_some() {
                        self.drag_last = grid_pos;
                    }
                    consumed = true;
                }
                if release_edge && self.drag_start.is_some() {
                    if let (Some(a), Some(b)) = (self.drag_start, self.drag_last) {
                        self.commit_box(a, b, place);
                    }
                    self.drag_start = None;
                    self.drag_last = None;
                    consumed = true;
                }
            } else {
                // Wheel over a marker: move it out-of-plane.
                if in_central && self.wheel_delta != 0.0 && !self.mouse_down {
                    if let Some(id) = self.hit_marker_slice(window) {
                        let step = (self.grid3d as f32 / 64.0).max(1.0);
                        let cell = self.marker_cell(id);
                        let (u, v, w) = self.slice_plane.from_xyz(
                            cell.0.round() as u32,
                            cell.1.round() as u32,
                            cell.2.round() as u32,
                        );
                        let w_new = (w as f32 + self.wheel_delta * step)
                            .clamp(0.0, self.grid3d as f32 - 1.0);
                        let (x, y, z) = self.slice_plane.to_xyz(u, v, w_new.round() as u32);
                        self.begin_marker_drag(id);
                        self.set_marker_cell(id, (x as f32, y as f32, z as f32));
                        self.finish_marker_drag();
                        consumed = true;
                    }
                }
                if click_edge && in_central {
                    if let Some(id) = self.hit_marker_slice(window) {
                        self.begin_marker_drag(id);
                        consumed = true;
                    }
                }
                if self.drag_marker.is_some() && self.mouse_down {
                    consumed = true;
                    if let Some(id) = self.drag_marker {
                        let cell = self.marker_cell(id);
                        let (u, v, w) = self.slice_plane.from_xyz(
                            cell.0.round() as u32,
                            cell.1.round() as u32,
                            cell.2.round() as u32,
                        );
                        if self.shift_down {
                            // Shift+drag: vertical mouse movement
                            // moves the out-of-plane coordinate.
                            let cells_per_pt = self.grid3d as f32 / rect_size[1].max(1.0);
                            self.drag_shift_accum += -delta.1 * cells_per_pt;
                            let w_new = (w as f32 + self.drag_shift_accum)
                                .clamp(0.0, self.grid3d as f32 - 1.0);
                            let (x, y, z) =
                                self.slice_plane.to_xyz(u, v, w_new.round() as u32);
                            self.set_marker_cell(id, (x as f32, y as f32, z as f32));
                        } else if let Some((gu, gv)) = grid_pos {
                            self.drag_shift_accum = 0.0;
                            let max = self.grid3d as f32 - 1.0;
                            let (x, y, z) = self.slice_plane.to_xyz(
                                gu.clamp(0.0, max).round() as u32,
                                gv.clamp(0.0, max).round() as u32,
                                w,
                            );
                            self.set_marker_cell(id, (x as f32, y as f32, z as f32));
                        }
                    }
                }
                if release_edge && self.drag_marker.is_some() {
                    self.finish_marker_drag();
                    consumed = true;
                }
            }
        }

        self.wheel_delta = 0.0;
        self.prev_mouse_pt = Some(mouse);
        consumed
    }

    /// Rebuild the surface-voxel cache when the voxel map changed.
    fn refresh_surface_cache(&mut self) {
        if self.voxels_dirty || self.surface_cache_grid != self.grid3d {
            let (surface, capped) =
                surface_voxels(&self.voxels, self.grid3d, MAX_DRAWN_BOXES);
            self.surface_cache = surface;
            self.surface_capped = capped;
            self.surface_cache_grid = self.grid3d;
        }
    }

    /// Padded row stride for pressure-plane readback (wgpu requires
    /// bytes_per_row to be a multiple of 256).
    fn pressure_padded_row(n: u32) -> u32 {
        ((n * 4 + 255) / 256) * 256
    }

    fn ensure_pressure_staging(&mut self) {
        if self.pressure_staging.is_some() && self.pressure_staging_grid == self.grid3d {
            return;
        }
        // Grid changed: any in-flight readback belongs to the old
        // buffers and is dropped.
        self.pressure_pending = None;
        self.pressure_map_results.clear();
        let n = self.grid3d;
        let size = (Self::pressure_padded_row(n) * n) as u64;
        self.pressure_staging = Some([0, 1, 2].map(|i| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("pressure plane staging {i}")),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        }));
        self.pressure_staging_grid = n;
    }

    /// Collect a finished GPU pressure-plane readback into egui
    /// textures (async; 1-2 frames of latency is fine for display).
    fn poll_pressure_readback(&mut self) {
        let Some((rx, grid)) = &self.pressure_pending else {
            return;
        };
        while let Ok(result) = rx.try_recv() {
            self.pressure_map_results.push(result);
        }
        if self.pressure_map_results.len() < 3 {
            return;
        }
        let grid = *grid;
        let results = std::mem::take(&mut self.pressure_map_results);
        self.pressure_pending = None;
        if grid != self.grid3d {
            // Stale readback for a previous grid: unmap whatever
            // mapped successfully and drop the data.
            if let Some(staging) = &self.pressure_staging {
                for (plane, ok) in results {
                    if ok {
                        staging[plane].unmap();
                    }
                }
            }
            return;
        }
        if results.iter().any(|&(_, ok)| !ok) {
            // A map failed: unmap the rest and skip this frame's
            // textures rather than reading unmapped memory.
            if let Some(staging) = &self.pressure_staging {
                for (plane, ok) in results {
                    if ok {
                        staging[plane].unmap();
                    }
                }
            }
            return;
        }
        let n = grid as usize;
        let padded = Self::pressure_padded_row(grid) as usize;
        let mut planes_rgba: Vec<Vec<u8>> = Vec::new();
        {
            let Some(staging) = &self.pressure_staging else {
                return;
            };
            for plane in 0..3 {
                let rgba = {
                    let data = staging[plane].slice(..).get_mapped_range();
                    let mut rgba = vec![0u8; n * n * 4];
                    for row in 0..n {
                        let src = &data[row * padded..row * padded + n * 4];
                        rgba[row * n * 4..(row + 1) * n * 4].copy_from_slice(src);
                    }
                    rgba
                };
                staging[plane].unmap();
                planes_rgba.push(rgba);
            }
        }
        for (plane, rgba) in planes_rgba.iter().enumerate() {
            self.set_pressure_texture(plane, grid, rgba);
        }
    }

    fn set_pressure_texture(&mut self, plane: usize, n: u32, rgba: &[u8]) {
        let image =
            egui::ColorImage::from_rgba_unmultiplied([n as usize, n as usize], rgba);
        match &mut self.pressure_textures[plane] {
            Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.pressure_textures[plane] = Some(self.egui_ctx.load_texture(
                    format!("pressure_plane_{plane}"),
                    image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
    }

    /// CPU-backend pressure planes: extract directly from the CPU
    /// field each frame (3 x n^2 cells, cheap next to the solver).
    fn update_pressure_textures_cpu(&mut self) {
        let source = (
            self.source3d.0.round() as u32,
            self.source3d.1.round() as u32,
            self.source3d.2.round() as u32,
        );
        let mut rgba = Vec::new();
        for (plane, (slice_plane, index)) in pressure_planes(source).into_iter().enumerate() {
            self.cpu_acoustic3d
                .render_pressure_plane_rgba(slice_plane, index, &mut rgba);
            self.set_pressure_texture(plane, self.grid3d, &rgba);
        }
    }

    /// Draw the 3D room view into the central rectangle with the
    /// egui painter (software projection, painter's algorithm).
    /// Identical on GPU/CPU backends; no extra wgpu pipeline.
    fn draw_3d_view(
        &mut self,
        painter: &egui::Painter,
        rect_min: [f32; 2],
        rect_size: [f32; 2],
    ) {
        let dims = self.room_dims();
        let n = self.grid3d;
        let proj = Projector::new(self.camera3d, dims, rect_min, rect_size);
        let rect = egui::Rect::from_min_size(
            egui::pos2(rect_min[0], rect_min[1]),
            egui::vec2(rect_size[0], rect_size[1]),
        );
        painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(20, 21, 26));
        let to_pos = |p: Vec3| -> (egui::Pos2, f32) {
            let (s, d) = proj.project(p);
            (egui::pos2(s[0], s[1]), d)
        };

        // Floor grid (1 m spacing).
        let grid_col = egui::Color32::from_rgba_unmultiplied(120, 130, 150, 70);
        let mut gx = 0.0;
        while gx <= dims[0] + 0.001 {
            let (a, _) = to_pos([gx, 0.0, 0.0]);
            let (b, _) = to_pos([gx, dims[1], 0.0]);
            painter.line_segment([a, b], egui::Stroke::new(1.0_f32, grid_col));
            gx += 1.0;
        }
        let mut gy = 0.0;
        while gy <= dims[1] + 0.001 {
            let (a, _) = to_pos([0.0, gy, 0.0]);
            let (b, _) = to_pos([dims[0], gy, 0.0]);
            painter.line_segment([a, b], egui::Stroke::new(1.0_f32, grid_col));
            gy += 1.0;
        }

        // Pressure planes through the source (textured quads),
        // far-to-near among themselves.
        if self.show_pressure3d {
            let source = (
                self.source3d.0.round() as u32,
                self.source3d.1.round() as u32,
                self.source3d.2.round() as u32,
            );
            let mut quads: Vec<(f32, usize, [(Vec3, [f32; 2]); 4])> = Vec::new();
            for (plane, (slice_plane, index)) in pressure_planes(source).into_iter().enumerate()
            {
                if self.pressure_textures[plane].is_none() {
                    continue;
                }
                let quad = plane_quad(slice_plane, index, n, dims);
                let centre = [
                    (quad[0].0[0] + quad[2].0[0]) * 0.5,
                    (quad[0].0[1] + quad[2].0[1]) * 0.5,
                    (quad[0].0[2] + quad[2].0[2]) * 0.5,
                ];
                let (_, depth) = proj.project(centre);
                quads.push((depth, plane, quad));
            }
            quads.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, plane, quad) in quads {
                let Some(handle) = &self.pressure_textures[plane] else {
                    continue;
                };
                let mut mesh = egui::Mesh::default();
                mesh.texture_id = handle.id();
                for (p, uv) in quad {
                    let (pos, _) = to_pos(p);
                    mesh.vertices.push(egui::epaint::Vertex {
                        pos,
                        uv: egui::pos2(uv[0], uv[1]),
                        color: egui::Color32::WHITE,
                    });
                }
                mesh.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
                painter.add(egui::Shape::mesh(mesh));
                // Plane outline.
                let pts: Vec<egui::Pos2> = quad.iter().map(|(p, _)| to_pos(*p).0).collect();
                painter.add(egui::Shape::closed_line(
                    pts,
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(160, 190, 230, 90),
                    ),
                ));
            }
        }

        // Current slice plane as a translucent quad.
        {
            let quad = plane_quad(self.slice_plane, self.slice_index, n, dims);
            let pts: Vec<egui::Pos2> = quad.iter().map(|(p, _)| to_pos(*p).0).collect();
            painter.add(egui::Shape::convex_polygon(
                pts.clone(),
                egui::Color32::from_rgba_unmultiplied(90, 160, 255, 36),
                egui::Stroke::new(
                    1.5_f32,
                    egui::Color32::from_rgba_unmultiplied(90, 160, 255, 170),
                ),
            ));
        }

        // Obstacle boxes: exposed, camera-facing faces only, depth
        // sorted into a single mesh.
        if self.show_walls3d {
            self.refresh_surface_cache();
            let fwd = self.camera3d.forward();
            let cell = [dims[0] / n as f32, dims[1] / n as f32, dims[2] / n as f32];
            // (normal, shade) per exposed-face bit.
            let faces: [(Vec3, f32); 6] = [
                ([-1.0, 0.0, 0.0], 0.72),
                ([1.0, 0.0, 0.0], 0.85),
                ([0.0, -1.0, 0.0], 0.62),
                ([0.0, 1.0, 0.0], 0.78),
                ([0.0, 0.0, -1.0], 0.5),
                ([0.0, 0.0, 1.0], 1.0),
            ];
            let mut draw_faces: Vec<(f32, [egui::Pos2; 4], egui::Color32)> = Vec::new();
            for v in &self.surface_cache {
                let min = [
                    v.x as f32 * cell[0],
                    v.y as f32 * cell[1],
                    v.z as f32 * cell[2],
                ];
                let max = [min[0] + cell[0], min[1] + cell[1], min[2] + cell[2]];
                let base = material_color(v.material);
                for (bit, (normal, shade)) in faces.iter().enumerate() {
                    if v.exposed_faces & (1 << bit) == 0 {
                        continue;
                    }
                    // Backface culling: visible when the outward
                    // normal points toward the viewer.
                    if normal[0] * fwd[0] + normal[1] * fwd[1] + normal[2] * fwd[2] >= 0.0 {
                        continue;
                    }
                    let corners: [Vec3; 4] = match bit {
                        0 => [
                            [min[0], min[1], min[2]],
                            [min[0], max[1], min[2]],
                            [min[0], max[1], max[2]],
                            [min[0], min[1], max[2]],
                        ],
                        1 => [
                            [max[0], min[1], min[2]],
                            [max[0], max[1], min[2]],
                            [max[0], max[1], max[2]],
                            [max[0], min[1], max[2]],
                        ],
                        2 => [
                            [min[0], min[1], min[2]],
                            [max[0], min[1], min[2]],
                            [max[0], min[1], max[2]],
                            [min[0], min[1], max[2]],
                        ],
                        3 => [
                            [min[0], max[1], min[2]],
                            [max[0], max[1], min[2]],
                            [max[0], max[1], max[2]],
                            [min[0], max[1], max[2]],
                        ],
                        4 => [
                            [min[0], min[1], min[2]],
                            [max[0], min[1], min[2]],
                            [max[0], max[1], min[2]],
                            [min[0], max[1], min[2]],
                        ],
                        _ => [
                            [min[0], min[1], max[2]],
                            [max[0], min[1], max[2]],
                            [max[0], max[1], max[2]],
                            [min[0], max[1], max[2]],
                        ],
                    };
                    let centre = [
                        (corners[0][0] + corners[2][0]) * 0.5,
                        (corners[0][1] + corners[2][1]) * 0.5,
                        (corners[0][2] + corners[2][2]) * 0.5,
                    ];
                    let (_, depth) = proj.project(centre);
                    let pts = [
                        to_pos(corners[0]).0,
                        to_pos(corners[1]).0,
                        to_pos(corners[2]).0,
                        to_pos(corners[3]).0,
                    ];
                    let col = egui::Color32::from_rgb(
                        (base[0] as f32 * shade) as u8,
                        (base[1] as f32 * shade) as u8,
                        (base[2] as f32 * shade) as u8,
                    );
                    draw_faces.push((depth, pts, col));
                }
            }
            draw_faces
                .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut mesh = egui::Mesh::default();
            for (_, pts, col) in draw_faces {
                let base_idx = mesh.vertices.len() as u32;
                for pos in pts {
                    mesh.vertices.push(egui::epaint::Vertex {
                        pos,
                        uv: egui::Pos2::ZERO,
                        color: col,
                    });
                }
                mesh.indices.extend_from_slice(&[
                    base_idx,
                    base_idx + 1,
                    base_idx + 2,
                    base_idx,
                    base_idx + 2,
                    base_idx + 3,
                ]);
            }
            painter.add(egui::Shape::mesh(mesh));
            if self.surface_capped {
                painter.text(
                    egui::pos2(rect_min[0] + 10.0, rect_min[1] + 10.0),
                    egui::Align2::LEFT_TOP,
                    format!("壁表示間引き中（最大 {} 個）", MAX_DRAWN_BOXES),
                    egui::FontId::proportional(12.0),
                    egui::Color32::from_rgb(255, 200, 120),
                );
            }
        }

        // Room box edges + dimension labels.
        let edge_col = egui::Color32::from_rgb(190, 198, 214);
        let corners: [Vec3; 8] = [
            [0.0, 0.0, 0.0],
            [dims[0], 0.0, 0.0],
            [dims[0], dims[1], 0.0],
            [0.0, dims[1], 0.0],
            [0.0, 0.0, dims[2]],
            [dims[0], 0.0, dims[2]],
            [dims[0], dims[1], dims[2]],
            [0.0, dims[1], dims[2]],
        ];
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for (a, b) in edges {
            painter.line_segment(
                [to_pos(corners[a]).0, to_pos(corners[b]).0],
                egui::Stroke::new(1.5_f32, edge_col),
            );
        }
        let dim_label = |p: Vec3, text: String| {
            painter.text(
                to_pos(p).0,
                egui::Align2::CENTER_CENTER,
                text,
                egui::FontId::proportional(12.0),
                edge_col,
            );
        };
        dim_label(
            [dims[0] * 0.5, 0.0, 0.0],
            format!("{:.1} m", dims[0]),
        );
        dim_label(
            [dims[0], dims[1] * 0.5, 0.0],
            format!("{:.1} m", dims[1]),
        );
        dim_label(
            [dims[0], dims[1], dims[2] * 0.5],
            format!("{:.1} m", dims[2]),
        );

        // Source -> listener lines.
        let source_m = cell_centre_m(self.source3d, dims, n);
        if self.show_links3d {
            let (s_pos, _) = to_pos(source_m);
            for &(lx, ly, lz) in &self.listeners3d {
                let lm = cell_centre_m((lx as f32, ly as f32, lz as f32), dims, n);
                let (l_pos, _) = to_pos(lm);
                painter.line_segment(
                    [s_pos, l_pos],
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(255, 210, 140, 110),
                    ),
                );
            }
        }

        // Markers always on top: source orange "S", listeners cyan.
        let draw_marker = |m: Vec3, label: &str, col: egui::Color32| {
            let (pos, _) = to_pos(m);
            painter.circle_filled(pos, 7.0, col);
            painter.circle_stroke(pos, 7.0, egui::Stroke::new(2.0_f32, egui::Color32::WHITE));
            painter.text(
                pos + egui::vec2(10.0, -6.0),
                egui::Align2::LEFT_CENTER,
                label,
                egui::FontId::proportional(13.0),
                col,
            );
            pos
        };
        let source_col = egui::Color32::from_rgb(255, 150, 40);
        let listener_col = egui::Color32::from_rgb(60, 220, 235);
        draw_marker(source_m, "S", source_col);
        for (i, &(lx, ly, lz)) in self.listeners3d.iter().enumerate() {
            let lm = cell_centre_m((lx as f32, ly as f32, lz as f32), dims, n);
            draw_marker(lm, &format!("L{}", i + 1), listener_col);
        }
        // Live coordinates while dragging.
        if let Some(id) = self.drag_marker {
            let m = cell_centre_m(self.marker_cell(id), dims, n);
            let (pos, _) = to_pos(m);
            painter.text(
                pos + egui::vec2(0.0, -18.0),
                egui::Align2::CENTER_CENTER,
                format!("x {:.2} / y {:.2} / z {:.2} m", m[0], m[1], m[2]),
                egui::FontId::proportional(12.0),
                egui::Color32::WHITE,
            );
        }

        // Axis indicator (bottom-left of the view).
        let origin = egui::pos2(rect_min[0] + 42.0, rect_min[1] + rect_size[1] - 42.0);
        let axes: [(Vec3, &str, egui::Color32); 3] = [
            ([1.0, 0.0, 0.0], "X", egui::Color32::from_rgb(240, 90, 90)),
            ([0.0, 1.0, 0.0], "Y", egui::Color32::from_rgb(110, 220, 110)),
            ([0.0, 0.0, 1.0], "Z", egui::Color32::from_rgb(100, 160, 255)),
        ];
        for (axis, label, col) in axes {
            let c = self.camera3d.rotate(axis);
            let end = origin + egui::vec2(c[0] * 30.0, -c[2] * 30.0);
            painter.line_segment([origin, end], egui::Stroke::new(2.0_f32, col));
            painter.text(
                end + egui::vec2(4.0, 0.0),
                egui::Align2::LEFT_CENTER,
                label,
                egui::FontId::proportional(12.0),
                col,
            );
        }
        painter.text(
            egui::pos2(rect_min[0] + rect_size[0] - 10.0, rect_min[1] + rect_size[1] - 10.0),
            egui::Align2::RIGHT_BOTTOM,
            "ドラッグ: 回転 / ホイール: ズーム / 右ドラッグ: 移動 / マーカーをドラッグ: 配置（Shift: 高さ）",
            egui::FontId::proportional(12.0),
            egui::Color32::from_rgb(170, 178, 195),
        );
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
        // v0.8 central-view input (3D camera, marker drag, box
        // tool). When consumed, the legacy brush handling below
        // skips this frame.
        let central_consumed = self.handle_central_input(window, grid_pos);
        self.poll_pressure_readback();
        if self.in_acoustic_3d()
            && self.view3d_mode
            && self.show_pressure3d
            && self.active_backend() == Backend::Cpu
        {
            self.update_pressure_textures_cpu();
        }
        // Acoustic pulse fires on the click edge (not while held).
        if self.mouse_down && !self.prev_mouse_down && !central_consumed {
            if self.module == Module::Acoustic
                && self.brush == Brush::Inject
                && grid_pos.is_some()
                && self.acoustic_source == AcousticSource::Pulse
            {
                self.pulse_pending = true;
            }
            // Acoustic listener placement: a probe-brush click adds
            // a listener (max MAX_LISTENERS, no duplicates). Moving
            // listeners invalidates the recording, so the run resets.
            if self.module == Module::Acoustic && self.brush == Brush::Probe {
                if let Some((gx, gy)) = grid_pos {
                    if self.acoustic_3d {
                        // Slice click sets (u, v); the out-of-plane
                        // coordinate comes from place_coord.
                        let pos = self.slice_plane.to_xyz(
                            gx as u32,
                            gy as u32,
                            self.place_coord.min(self.grid3d - 1),
                        );
                        if !self.listeners3d.contains(&pos) {
                            if self.listeners3d.len() < MAX_LISTENERS {
                                self.listeners3d.push(pos);
                                self.sync_listeners();
                                self.reset_requested = true;
                                self.status_msg = format!(
                                    "リスナー {} を追加しました（記録はリセットされます）",
                                    self.listeners3d.len()
                                );
                            } else {
                                self.status_msg =
                                    format!("リスナーは最大 {} 個までです", MAX_LISTENERS);
                            }
                        }
                    } else {
                        let pos = (gx as u32, gy as u32);
                        if !self.listeners.contains(&pos) {
                            if self.listeners.len() < MAX_LISTENERS {
                                self.listeners.push(pos);
                                self.sync_listeners();
                                self.reset_requested = true;
                                self.status_msg = format!(
                                    "リスナー {} を追加しました（記録はリセットされます）",
                                    self.listeners.len()
                                );
                            } else {
                                self.status_msg =
                                    format!("リスナーは最大 {} 個までです", MAX_LISTENERS);
                            }
                        }
                    }
                }
            }
        }
        // Wall-tool drag bookkeeping (v0.4): remember where a wall drag
        // started and where it currently is, for Line / Rect shapes.
        let wall_value = match self.brush {
            Brush::Obstacle => Some(1.0),
            Brush::Erase => Some(0.0),
            _ => None,
        };
        if self.mouse_down && !self.prev_mouse_down && !central_consumed {
            if wall_value.is_some() {
                self.drag_start = grid_pos;
                self.drag_last = grid_pos;
            }
        }
        let in_3d = self.module == Module::Acoustic && self.acoustic_3d;
        if !self.mouse_down && self.prev_mouse_down && !central_consumed {
            // Release edge: the Rect tool commits its outline now.
            if self.wall_tool == WallTool::Rect {
                if let (Some(v), Some(a), Some(b)) =
                    (wall_value, self.drag_start, self.drag_last)
                {
                    if in_3d {
                        self.rasterise_voxel_rect_outline(a, b, v);
                    } else {
                        self.rasterise_rect_outline(a, b, v);
                    }
                }
            }
            self.drag_start = None;
            self.drag_last = None;
        }
        if self.mouse_down && !central_consumed {
            if let Some((gx, gy)) = grid_pos {
                match self.brush {
                    Brush::Obstacle | Brush::Erase => {
                        let v = wall_value.unwrap_or(1.0);
                        match self.wall_tool {
                            WallTool::Point => {
                                if in_3d {
                                    self.rasterise_voxel(gx, gy, v);
                                } else {
                                    self.rasterise_obstacle(gx, gy, v);
                                }
                            }
                            WallTool::Line => {
                                let (px, py) = self.prev_grid_pos.unwrap_or((gx, gy));
                                if in_3d {
                                    self.rasterise_voxel_segment(px, py, gx, gy, v);
                                } else {
                                    self.rasterise_segment(px, py, gx, gy, v);
                                }
                            }
                            WallTool::Rect => {
                                // Committed on release; just track the corner.
                            }
                            WallTool::BoxPlace | WallTool::BoxErase => {
                                // 3D box tools are handled in
                                // handle_central_input; in 2D they
                                // fall back to point stamps.
                                if !in_3d {
                                    self.rasterise_obstacle(gx, gy, v);
                                }
                            }
                        }
                        self.drag_last = Some((gx, gy));
                    }
                    Brush::Probe => {
                        // Acoustic listeners are added on the click
                        // edge (above); Wave keeps the single probe.
                        if self.module != Module::Acoustic {
                            self.probe_pos = (gx as u32, gy as u32);
                        }
                    }
                    Brush::Inject => {
                        if in_3d {
                            // Slice click sets the in-plane source
                            // coordinates; the out-of-plane one is
                            // the place_coord slider.
                            let (x, y, z) = self.slice_plane.to_xyz(
                                gx as u32,
                                gy as u32,
                                self.place_coord.min(self.grid3d - 1),
                            );
                            self.source3d = (x as f32, y as f32, z as f32);
                        } else {
                            self.source_pos = (gx, gy);
                        }
                    }
                    Brush::Emitter => {
                        // Place/move the selected fluid emitter.
                        if self.module == Module::Fluid {
                            if let Some(e) = self.emitters.get_mut(self.selected_emitter) {
                                e.x = gx;
                                e.y = gy;
                            }
                        }
                    }
                }
            }
        }

        // ---- egui UI ----
        let module_before = self.module;
        let room_width_before = self.room_width_m;
        let room_height_before = self.room_height_m;
        let room_depth_before = self.room_depth_m;
        let dimension_before = self.acoustic_3d;
        let grid3d_before = self.grid3d;
        let raw_input = self.egui_state.take_egui_input(window);
        let mut new_grid: Option<u32> = None;
        let mut new_mode: Option<ComputeMode> = None;
        let mut analyse_requested = false;
        let mut fire_pulse = false;
        // v0.4 dialog actions (executed after the egui pass).
        let mut save_project_req = false;
        let mut load_project_req = false;
        let mut save_png_req = false;
        let mut export_csv_req = false;
        let mut export_wav_req = false;
        let mut export_wavecsv_req = false;
        let mut store_ref_req = false;
        let mut clear_ref_req = false;
        let mut clear_walls_req = false;
        let mut extrude_req = false;
        let mut remove_listener_req: Option<usize> = None;
        let ctx = self.egui_ctx.clone();
        let full_output = ctx.run(raw_input, |ctx| {
            egui::SidePanel::left("controls")
                .exact_width(PANEL_WIDTH_POINTS)
                .show(ctx, |ui| {
                    // ---- Always-visible header (v0.5 tab layout) ----
                    ui.heading(format!(
                        "Hybrid Sim Studio v{}",
                        env!("CARGO_PKG_VERSION")
                    ));
                    // Header shows the selected module's effective
                    // backend: GPU creation is isolated per module,
                    // so Acoustic can be on CPU while Wave/Fluid
                    // still run on the GPU.
                    match self.active_backend() {
                        Backend::Gpu => {
                            ui.label(format!("Backend: GPU ({})", self.adapter_name));
                        }
                        Backend::Cpu => {
                            ui.label(format!(
                                "Backend: CPU (Rayon, {} threads)",
                                rayon::current_num_threads()
                            ));
                            if self.backend == Backend::Gpu && self.gpu_sims_any() {
                                ui.label(format!(
                                    "GPUアダプタ: {}（他モジュールではGPU利用可）",
                                    self.adapter_name
                                ));
                            } else {
                                ui.label(format!("描画アダプタ: {}", self.adapter_name));
                            }
                        }
                    }
                    ui.label(format!(
                        "FPS: {:.1} / ステップ時間: {:.2} ms",
                        self.fps_ema, self.step_ms_ema
                    ));
                    if self.mode != ComputeMode::Cpu && !self.gpu_errors.is_empty() {
                        for err in &self.gpu_errors {
                            ui.colored_label(
                                egui::Color32::RED,
                                format!("GPUフォールバック: {err}"),
                            );
                        }
                        if self.gpu_sims_any() {
                            ui.colored_label(
                                egui::Color32::RED,
                                "上記モジュールだけCPUで実行し、他はGPUを使います",
                            );
                        } else {
                            ui.colored_label(
                                egui::Color32::RED,
                                "全モジュールをCPUで実行します",
                            );
                        }
                    }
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
                    if !self.status_msg.is_empty() {
                        ui.label(&self.status_msg);
                    }
                    ui.separator();

                    // ---- Tab row ----
                    // Fluid has no source/listener or analysis content,
                    // so those tabs are hidden for it (no empty tabs).
                    let show_source_tab = self.module != Module::Fluid;
                    let show_analysis_tab = self.module != Module::Fluid;
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut self.active_tab, PanelTab::Simulation, "シミュレーション");
                        ui.selectable_value(&mut self.active_tab, PanelTab::Edit, "編集");
                        if show_source_tab {
                            ui.selectable_value(&mut self.active_tab, PanelTab::SourceListener, "音源・リスナー");
                        }
                        if show_analysis_tab {
                            ui.selectable_value(&mut self.active_tab, PanelTab::Analysis, "解析");
                        }
                        ui.selectable_value(&mut self.active_tab, PanelTab::Project, "プロジェクト");
                    });
                    let effective_tab = match self.active_tab {
                        PanelTab::SourceListener if !show_source_tab => PanelTab::Simulation,
                        PanelTab::Analysis if !show_analysis_tab => PanelTab::Simulation,
                        t => t,
                    };
                    ui.separator();

                    egui::ScrollArea::vertical().show(ui, |ui| {
                        match effective_tab {
                            PanelTab::Simulation => {
                                ui.label("計算バックエンド");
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

                                if self.module == Module::Acoustic && self.acoustic_3d {
                                    ui.label("グリッド解像度 (3D)");
                                    let mut g3 = self.grid3d;
                                    egui::ComboBox::from_id_source("grid3d")
                                        .selected_text(format!("{g3}^3"))
                                        .show_ui(ui, |ui| {
                                            for v in GRID3D_SIZES {
                                                ui.selectable_value(
                                                    &mut g3,
                                                    v,
                                                    format!("{v} x {v} x {v}"),
                                                );
                                            }
                                        });
                                    if g3 != self.grid3d {
                                        self.grid3d = g3;
                                    }
                                    let g = self.acoustic_grid3d();
                                    ui.label(format!(
                                        "セル数: {} / 推定メモリ: 約 {:.0} MB",
                                        g.cells,
                                        acoustic3d_memory_mb(self.grid3d)
                                    ));
                                    if self.active_backend() == Backend::Cpu && self.grid3d >= 192 {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(255, 165, 0),
                                            "警告: CPU計算で 192^3 以上は非常に遅くなります（GPU推奨）",
                                        );
                                    }
                                } else {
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
                                match self.module {
                                    Module::Wave => {
                                        ui.label("Wave パラメータ");
                                        ui.add(egui::Slider::new(&mut self.wave_damping, 0.90..=1.0).text("減衰"));
                                        ui.add(egui::Slider::new(&mut self.wave_speed, 0.05..=0.5).text("波速"));
                                        ui.horizontal(|ui| {
                                            ui.label("サブステップ");
                                            for v in [1u32, 2, 4] {
                                                ui.selectable_value(&mut self.wave_substeps, v, v.to_string());
                                            }
                                        });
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
                                        ui.separator();
                                        ui.label("粒子表示");
                                        if ui.checkbox(&mut self.particles_on, "粒子を表示").changed() && self.particles_on {
                                            self.particles_reset = true;
                                        }
                                        if self.particles_on {
                                            ui.horizontal(|ui| {
                                                ui.label("粒子数");
                                                let prev = self.particle_count;
                                                for v in [1_000u32, 10_000, 50_000, 100_000] {
                                                    ui.selectable_value(&mut self.particle_count, v, format!("{}k", v / 1000));
                                                }
                                                if self.particle_count != prev {
                                                    self.particles_reset = true;
                                                }
                                            });
                                            ui.add(egui::Slider::new(&mut self.particle_lifetime, 0.5..=10.0).text("粒子寿命 s"));
                                            ui.horizontal(|ui| {
                                                ui.label("粒子の色");
                                                ui.selectable_value(&mut self.particle_color_speed, true, "速度で色付け");
                                                ui.selectable_value(&mut self.particle_color_speed, false, "白");
                                            });
                                        }
                                        ui.label("ドラッグで煙と力を注入します（注入ブラシ）");
                                        ui.separator();
                                        ui.label("エミッター（連続注入）");
                                        ui.label("配置: 編集タブの「エミッター配置」ブラシでクリック/ドラッグ");
                                        let mut remove_emitter_req: Option<usize> = None;
                                        for i in 0..self.emitters.len() {
                                            ui.horizontal(|ui| {
                                                ui.selectable_value(
                                                    &mut self.selected_emitter,
                                                    i,
                                                    format!("E{}", i + 1),
                                                );
                                                ui.checkbox(&mut self.emitters[i].enabled, "有効");
                                                if self.emitters.len() > 1
                                                    && ui.button("削除").clicked()
                                                {
                                                    remove_emitter_req = Some(i);
                                                }
                                            });
                                        }
                                        if let Some(i) = remove_emitter_req {
                                            self.emitters.remove(i);
                                            if self.selected_emitter >= self.emitters.len() {
                                                self.selected_emitter =
                                                    self.emitters.len().saturating_sub(1);
                                            }
                                        }
                                        if self.emitters.len() < MAX_EMITTERS
                                            && ui.button("エミッター追加").clicked()
                                        {
                                            const EMITTER_COLORS: [[f32; 3]; MAX_EMITTERS] = [
                                                [1.0, 0.45, 0.15],
                                                [0.2, 0.6, 1.0],
                                                [0.3, 1.0, 0.4],
                                                [1.0, 0.8, 0.2],
                                            ];
                                            let idx = self.emitters.len();
                                            self.emitters.push(Emitter::new(
                                                self.grid as f32 * 0.25,
                                                self.grid as f32 * 0.5,
                                                EMITTER_COLORS[idx % MAX_EMITTERS],
                                            ));
                                            self.selected_emitter = idx;
                                        }
                                        if let Some(e) =
                                            self.emitters.get_mut(self.selected_emitter)
                                        {
                                            let gmax = self.grid as f32 - 1.0;
                                            ui.add(egui::Slider::new(&mut e.x, 0.0..=gmax).text("位置 x"));
                                            ui.add(egui::Slider::new(&mut e.y, 0.0..=gmax).text("位置 y"));
                                            ui.add(egui::Slider::new(&mut e.angle_deg, 0.0..=360.0).text("方向 °（0=右、90=下）"));
                                            ui.add(egui::Slider::new(&mut e.speed, 0.0..=300.0).text("速度 cells/s"));
                                            ui.add(egui::Slider::new(&mut e.radius, 1.0..=32.0).text("半径"));
                                            ui.add(egui::Slider::new(&mut e.dye_amount, 0.0..=2.0).text("染料量"));
                                            ui.horizontal(|ui| {
                                                ui.label("染料色");
                                                ui.color_edit_button_rgb(&mut e.color);
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("モード");
                                                ui.selectable_value(&mut e.pulse, false, "連続");
                                                ui.selectable_value(&mut e.pulse, true, "パルス");
                                            });
                                            if e.pulse {
                                                ui.add(egui::Slider::new(&mut e.period_s, 0.1..=10.0).text("周期 s"));
                                                ui.add(egui::Slider::new(&mut e.duty, 0.0..=1.0).text("デューティ比"));
                                            }
                                        }
                                    }
                                    Module::Acoustic => {
                                        ui.label("次元");
                                        ui.horizontal(|ui| {
                                            ui.selectable_value(&mut self.acoustic_3d, false, "2D");
                                            ui.selectable_value(&mut self.acoustic_3d, true, "3D");
                                        });
                                        if self.acoustic_3d {
                                            ui.label("3D: 部屋の幅×奥行き×高さ、6面の材料、スライス表示で編集します");
                                            ui.label("部屋の寸法・音源・リスナーは「音源・リスナー」タブ、面材料とスライスは「編集」タブです");
                                        } else {
                                            ui.label("Acoustic の計算設定は「音源・リスナー」タブにあります");
                                            ui.label("部屋の寸法・音源・リスナー・ステップ予算はそちらで設定してください");
                                        }
                                    }
                                }

                                ui.separator();
                                match self.active_backend() {
                                    Backend::Gpu => {
                                        ui.label("CPU: UI / 障害物 / 統計 / 解析");
                                        ui.label("GPU: 現在モジュールのシミュレーション本体 (Compute Shader)");
                                    }
                                    Backend::Cpu => {
                                        ui.label("CPU: UI / 障害物 / 統計 + 現在モジュールの本体 (Rayon)");
                                        if self.backend == Backend::Gpu && self.gpu_sims_any() {
                                            ui.label("GPU: 他モジュールの計算 + 表示");
                                        } else {
                                            ui.label("GPU: 表示のみ (テクスチャ描画)");
                                        }
                                    }
                                }
                            }
                            PanelTab::Edit => {
                                ui.label("ブラシ");
                                ui.horizontal_wrapped(|ui| {
                                    ui.selectable_value(&mut self.brush, Brush::Inject, "注入");
                                    ui.selectable_value(&mut self.brush, Brush::Obstacle, "壁");
                                    ui.selectable_value(&mut self.brush, Brush::Erase, "壁消去");
                                    let probe_label = if self.module == Module::Acoustic {
                                        "リスナー追加"
                                    } else {
                                        "プローブ"
                                    };
                                    ui.selectable_value(&mut self.brush, Brush::Probe, probe_label)
                                        .on_hover_text(if self.module == Module::Acoustic {
                                            "クリックでリスナーを追加（最大4個）"
                                        } else {
                                            "クリックでプローブ位置を置く"
                                        });
                                    if self.module == Module::Fluid {
                                        ui.selectable_value(&mut self.brush, Brush::Emitter, "エミッター配置")
                                            .on_hover_text("クリック/ドラッグで選択中のエミッターを置く");
                                    }
                                });
                                if matches!(self.brush, Brush::Obstacle | Brush::Erase)
                                    || (self.module == Module::Acoustic && self.acoustic_3d)
                                {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("壁ツール");
                                        ui.selectable_value(&mut self.wall_tool, WallTool::Point, "点");
                                        ui.selectable_value(&mut self.wall_tool, WallTool::Line, "直線");
                                        ui.selectable_value(&mut self.wall_tool, WallTool::Rect, "矩形")
                                            .on_hover_text("ドラッグして離すと枠を描きます");
                                        if self.module == Module::Acoustic && self.acoustic_3d {
                                            ui.selectable_value(&mut self.wall_tool, WallTool::BoxPlace, "箱を置く")
                                                .on_hover_text("スライス表示でドラッグした範囲に、下の奥行き範囲で箱を置きます");
                                            ui.selectable_value(&mut self.wall_tool, WallTool::BoxErase, "箱を消す")
                                                .on_hover_text("スライス表示でドラッグした範囲の箱を消します");
                                        }
                                    });
                                }
                                ui.add(egui::Slider::new(&mut self.brush_radius, 1.0..=24.0).text("ブラシ半径"));
                                if ui.button("壁を全消去").clicked() {
                                    clear_walls_req = true;
                                }

                                if self.module == Module::Acoustic && self.acoustic_3d {
                                    ui.separator();
                                    ui.label("3D 表示");
                                    ui.horizontal(|ui| {
                                        ui.selectable_value(&mut self.view3d_mode, true, "3Dビュー");
                                        ui.selectable_value(&mut self.view3d_mode, false, "スライス");
                                    });
                                    ui.horizontal_wrapped(|ui| {
                                        ui.checkbox(&mut self.show_walls3d, "壁表示");
                                        ui.checkbox(&mut self.show_pressure3d, "圧力表示");
                                        ui.checkbox(&mut self.show_links3d, "音源-リスナー線");
                                    });
                                    if ui.button("視点リセット").clicked() {
                                        self.camera3d.reset();
                                    }
                                    if self.surface_capped {
                                        ui.label(format!(
                                            "壁表示間引き中（最大 {} 個）",
                                            MAX_DRAWN_BOXES
                                        ));
                                    }
                                    ui.label("3Dビュー: ドラッグで回転、ホイールでズーム、右ドラッグで移動。音源S・リスナーLは掴んでドラッグ（Shiftで高さ）");
                                    ui.label("スライス: マーカーをドラッグで移動、Shift+ドラッグ/ホイールで面外方向");
                                    ui.separator();
                                    ui.label("箱ツール（スライス表示でドラッグ）");
                                    ui.checkbox(&mut self.box_full_depth, "全奥行き");
                                    if !self.box_full_depth {
                                        let axis_len = match self.slice_plane {
                                            SlicePlane::Xy => self.room_height_m,
                                            SlicePlane::Xz => self.room_depth_m,
                                            SlicePlane::Yz => self.room_width_m,
                                        };
                                        ui.add(
                                            egui::Slider::new(
                                                &mut self.box_depth_start_m,
                                                0.0..=axis_len,
                                            )
                                            .text(format!(
                                                "奥行き開始 m ({})",
                                                self.slice_plane.out_axis_name()
                                            )),
                                        );
                                        ui.add(
                                            egui::Slider::new(
                                                &mut self.box_depth_end_m,
                                                0.0..=axis_len,
                                            )
                                            .text(format!(
                                                "奥行き終了 m ({})",
                                                self.slice_plane.out_axis_name()
                                            )),
                                        );
                                    }
                                    ui.label("配置プリセット（既存の障害物に追加）");
                                    ui.horizontal_wrapped(|ui| {
                                        for preset in LayoutPreset::ALL {
                                            if ui.button(preset.label()).clicked() {
                                                let byte =
                                                    self.selected_material as u8 + 1;
                                                let dims = self.room_dims();
                                                let changed = apply_layout_preset(
                                                    &mut self.voxels,
                                                    self.grid3d,
                                                    dims,
                                                    preset,
                                                    byte,
                                                );
                                                self.voxels_dirty = true;
                                                self.status_msg = format!(
                                                    "{}（{} ボクセル変更）",
                                                    preset.label(),
                                                    changed
                                                );
                                            }
                                        }
                                    });
                                    ui.separator();
                                    ui.label("3D 表示スライス");
                                    ui.horizontal(|ui| {
                                        ui.label("平面");
                                        ui.selectable_value(&mut self.slice_plane, SlicePlane::Xy, "XY (平面図)");
                                        ui.selectable_value(&mut self.slice_plane, SlicePlane::Xz, "XZ (正面)");
                                        ui.selectable_value(&mut self.slice_plane, SlicePlane::Yz, "YZ (側面)");
                                    });
                                    let n3 = self.grid3d;
                                    if self.slice_index >= n3 {
                                        self.slice_index = n3 - 1;
                                    }
                                    ui.add(
                                        egui::Slider::new(&mut self.slice_index, 0..=(n3 - 1))
                                            .text(format!("スライス位置 ({})", self.slice_plane.out_axis_name())),
                                    );
                                    ui.label("壁ブラシはこのスライス上に描きます");
                                    if ui
                                        .button("2D配置を押し出す")
                                        .on_hover_text("2Dモードの壁配置をXY平面に写して高さ方向へ押し出します")
                                        .clicked()
                                    {
                                        extrude_req = true;
                                    }
                                    ui.separator();
                                    ui.label("部屋の6面の材料");
                                    let face_names: Vec<String> =
                                        self.materials.iter().map(|m| m.name.clone()).collect();
                                    for f in 0..6 {
                                        ui.horizontal(|ui| {
                                            ui.label(FACE_NAMES[f]);
                                            let cur = face_names
                                                .get(self.face_materials[f])
                                                .cloned()
                                                .unwrap_or_default();
                                            egui::ComboBox::from_id_source(format!("face_material_{f}"))
                                                .selected_text(cur)
                                                .show_ui(ui, |ui| {
                                                    for (i, name) in face_names.iter().enumerate() {
                                                        if ui
                                                            .selectable_value(&mut self.face_materials[f], i, name)
                                                            .changed()
                                                        {
                                                            self.materials_dirty = true;
                                                        }
                                                    }
                                                });
                                        });
                                    }
                                }

                                if self.module == Module::Acoustic {
                                    ui.separator();
                                    ui.label("壁の材料（壁ブラシで塗る材料）");
                                    ui.label("吸音率αは代表値です（125/250/500/1k/2k/4k Hz）");
                                    let material_names: Vec<String> =
                                        self.materials.iter().map(|m| m.name.clone()).collect();
                                    for (i, name) in material_names.iter().enumerate() {
                                        ui.selectable_value(&mut self.selected_material, i, name);
                                    }
                                    if let Some(m) = self.materials.get(self.selected_material) {
                                        ui.label(format!(
                                            "α: {:.2} / {:.2} / {:.2} / {:.2} / {:.2} / {:.2}",
                                            m.alpha[0], m.alpha[1], m.alpha[2], m.alpha[3], m.alpha[4], m.alpha[5]
                                        ));
                                        ui.label(format!(
                                            "2帯域近似: 低域α {:.3} / 高域α {:.3}",
                                            m.alpha_low(),
                                            m.alpha_high()
                                        ));
                                    }
                                    if self.selected_material == CUSTOM_MATERIAL_INDEX {
                                        ui.label("カスタム材料の帯域別α");
                                        let band_names = ["125 Hz", "250 Hz", "500 Hz", "1 kHz", "2 kHz", "4 kHz"];
                                        for b in 0..6 {
                                            let resp = ui.add(
                                                egui::Slider::new(
                                                    &mut self.materials[CUSTOM_MATERIAL_INDEX].alpha[b],
                                                    0.0..=1.0,
                                                )
                                                .text(band_names[b]),
                                            );
                                            if resp.changed() {
                                                self.materials_dirty = true;
                                            }
                                        }
                                    }
                                    if !self.acoustic_3d {
                                        ui.separator();
                                        ui.label("外周（部屋の境界）の材料");
                                        let outer_name = self
                                            .materials
                                            .get(self.outer_material)
                                            .map(|m| m.name.clone())
                                            .unwrap_or_default();
                                        egui::ComboBox::from_id_source("outer_material")
                                            .selected_text(outer_name)
                                            .show_ui(ui, |ui| {
                                                for (i, name) in material_names.iter().enumerate() {
                                                    if ui.selectable_value(&mut self.outer_material, i, name).changed() {
                                                        self.materials_dirty = true;
                                                    }
                                                }
                                            });
                                    }
                                    ui.label("吸音モデル: 壁隣接セルで圧力を低域/高域に分け、帯域αで減衰させる2帯域近似です");
                                }
                            }
                            PanelTab::SourceListener => match self.module {
                                Module::Acoustic => {
                                // Room presets (v0.8): dimensions + 6
                                // face materials in one click.
                                // Obstacles are kept; switches to 3D.
                                ui.label("部屋プリセット（寸法と6面の材料を一括設定、障害物は保持）");
                                ui.horizontal_wrapped(|ui| {
                                    for preset in ROOM_PRESETS {
                                        if ui
                                            .button(preset.name)
                                            .on_hover_text(format!(
                                                "{:.1} x {:.1} x {:.1} m",
                                                preset.dims[0], preset.dims[1], preset.dims[2]
                                            ))
                                            .clicked()
                                        {
                                            self.room_width_m = preset.dims[0];
                                            self.room_depth_m = preset.dims[1];
                                            self.room_height_m = preset.dims[2];
                                            self.face_materials = preset.face_materials;
                                            self.materials_dirty = true;
                                            self.acoustic_3d = true;
                                            self.view3d_mode = true;
                                            self.status_msg = format!(
                                                "部屋プリセット「{}」を適用しました（障害物は保持）",
                                                preset.name
                                            );
                                        }
                                    }
                                });
                                ui.separator();
                                if self.acoustic_3d {
                                    let g = self.acoustic_grid3d();
                                    let n3 = self.grid3d;
                                    ui.label("部屋と物理量 (3D FDTD)");
                                    ui.add(egui::Slider::new(&mut self.room_width_m, 2.0..=30.0).text("部屋の幅 m (x)"));
                                    ui.add(egui::Slider::new(&mut self.room_depth_m, 2.0..=30.0).text("部屋の奥行き m (y)"));
                                    ui.add(egui::Slider::new(&mut self.room_height_m, 2.0..=30.0).text("部屋の高さ m (z)"));
                                    ui.label(format!(
                                        "部屋: {:.1} x {:.1} x {:.1} m / dx: {:.2} mm / dy: {:.2} mm / dz: {:.2} mm / dt: {:.1} µs",
                                        self.room_width_m, self.room_depth_m, self.room_height_m,
                                        g.dx_m * 1000.0, g.dy_m * 1000.0, g.dz_m * 1000.0, g.dt_s * 1e6
                                    ));
                                    ui.label(format!("精度限界 f_max: {:.0} Hz (10点/波長)", g.f_max_hz));
                                    ui.label(format!("サンプルレート: {:.0} Hz", g.sample_rate_hz));
                                    ui.label(format!(
                                        "セル数: {} / 推定メモリ: 約 {:.0} MB",
                                        g.cells,
                                        acoustic3d_memory_mb(n3)
                                    ));
                                    if self.active_backend() == Backend::Cpu && n3 >= 192 {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(255, 165, 0),
                                            "警告: CPU計算で 192^3 以上は非常に遅くなります（GPU推奨）",
                                        );
                                    }

                                    ui.separator();
                                    ui.label("音源");
                                    ui.horizontal(|ui| {
                                        ui.selectable_value(&mut self.acoustic_source, AcousticSource::Pulse, "Pulse");
                                        ui.selectable_value(&mut self.acoustic_source, AcousticSource::Sine, "Sine");
                                    });
                                    if self.acoustic_source == AcousticSource::Sine {
                                        let f_hi = 4000.0f32.min(g.f_max_hz);
                                        if self.sine_freq_hz > f_hi {
                                            self.sine_freq_hz = f_hi;
                                        }
                                        ui.add(egui::Slider::new(&mut self.sine_freq_hz, 20.0..=f_hi).text("周波数 Hz"));
                                    } else if ui.button("パルス発射").clicked() {
                                        fire_pulse = true;
                                    }
                                    ui.label(format!(
                                        "音源位置 (x, y, z): ({:.0}, {:.0}, {:.0})",
                                        self.source3d.0, self.source3d.1, self.source3d.2
                                    ));
                                    let max_c = n3 as f32 - 1.0;
                                    ui.add(egui::Slider::new(&mut self.source3d.0, 0.0..=max_c).text("音源 x"));
                                    ui.add(egui::Slider::new(&mut self.source3d.1, 0.0..=max_c).text("音源 y"));
                                    ui.add(egui::Slider::new(&mut self.source3d.2, 0.0..=max_c).text("音源 z"));

                                    ui.separator();
                                    ui.label(format!("リスナー一覧（{} / {}）", self.listeners3d.len(), MAX_LISTENERS));
                                    ui.label("追加: 編集タブの「リスナー追加」ブラシでスライスをクリック");
                                    if self.place_coord >= n3 {
                                        self.place_coord = n3 - 1;
                                    }
                                    ui.add(
                                        egui::Slider::new(&mut self.place_coord, 0..=(n3 - 1))
                                            .text(format!("配置位置 ({})", self.slice_plane.out_axis_name())),
                                    );
                                    ui.label("クリックで置く音源/リスナーの面外座標です");
                                    let mut remove_idx3: Option<usize> = None;
                                    let mut listener_moved = false;
                                    for i in 0..self.listeners3d.len() {
                                        let (lx, ly, lz) = self.listeners3d[i];
                                        ui.horizontal(|ui| {
                                            ui.label(format!("L{}: ({}, {}, {})", i + 1, lx, ly, lz));
                                            if self.listeners3d.len() > 1 && ui.button("削除").clicked() {
                                                remove_idx3 = Some(i);
                                            }
                                        });
                                        let max_i = n3 - 1;
                                        let mut pos = self.listeners3d[i];
                                        let mut changed = false;
                                        changed |= ui
                                            .add(egui::Slider::new(&mut pos.0, 0..=max_i).text(format!("L{} x", i + 1)))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut pos.1, 0..=max_i).text(format!("L{} y", i + 1)))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut pos.2, 0..=max_i).text(format!("L{} z", i + 1)))
                                            .changed();
                                        if changed {
                                            self.listeners3d[i] = pos;
                                            listener_moved = true;
                                        }
                                    }
                                    if listener_moved {
                                        // Moving a listener invalidates
                                        // the recording (same as drag).
                                        self.sync_listeners();
                                        self.reset_requested = true;
                                    }
                                    if let Some(i) = remove_idx3 {
                                        remove_listener_req = Some(i);
                                    }

                                    ui.separator();
                                    ui.label("計算の進み方");
                                    ui.horizontal(|ui| {
                                        ui.label("ステップ/フレーム");
                                        for v in [10u32, 50, 200, 1000] {
                                            ui.selectable_value(&mut self.step_budget, v, v.to_string());
                                        }
                                    });
                                    ui.label(format!("シミュレーション時間: {:.1} ms", self.acoustic_sim_time * 1000.0));
                                    if self.acoustic_real_time > 0.0 {
                                        ui.label(format!(
                                            "実行速度: {:.3} x (sim秒/実秒)",
                                            self.acoustic_sim_time / self.acoustic_real_time
                                        ));
                                    }
                                    let recorded_s = (self.acoustic_steps.min(HISTORY_CAP as u64) as f32) * g.dt_s;
                                    let cap_s = HISTORY_CAP as f32 * g.dt_s;
                                    ui.label(format!("記録: {recorded_s:.2} s / 最大 {cap_s:.2} s"));
                                    if self.step_ms_ema > 0.0 && self.acoustic_steps_last_frame > 0 {
                                        let sps = self.acoustic_steps_last_frame as f32
                                            / (self.step_ms_ema / 1000.0);
                                        let mcups = g.cells as f32 * sps / 1e6;
                                        ui.label(format!(
                                            "スループット: {mcups:.0} MCUPS ({sps:.0} steps/s、ステップ時間からの概算)"
                                        ));
                                    }
                                } else {
                                    let ag = acoustic_grid_params_rect(self.room_width_m, self.room_height_m, self.grid);
                                    ui.label("部屋と物理量 (FDTD)");
                                    ui.add(egui::Slider::new(&mut self.room_width_m, 2.0..=30.0).text("部屋の幅 m"));
                                    ui.add(egui::Slider::new(&mut self.room_height_m, 2.0..=30.0).text("部屋の高さ m"));
                                    ui.label(format!(
                                        "部屋: {:.1} x {:.1} m / dx: {:.2} mm / dy: {:.2} mm / dt: {:.1} µs",
                                        self.room_width_m, self.room_height_m,
                                        ag.dx_m * 1000.0, ag.dy_m * 1000.0, ag.dt_s * 1e6
                                    ));
                                    ui.label(format!("精度限界 f_max: {:.0} Hz (10点/波長)", ag.f_max_hz));
                                    ui.label(format!("サンプルレート: {:.0} Hz", ag.sample_rate_hz));

                                    ui.separator();
                                    ui.label("音源");
                                    ui.horizontal(|ui| {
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
                                    ui.label(format!(
                                        "音源位置: ({:.0}, {:.0})（注入ブラシでクリック）",
                                        self.source_pos.0, self.source_pos.1
                                    ));

                                    ui.separator();
                                    ui.label(format!("リスナー一覧（{} / {}）", self.listeners.len(), MAX_LISTENERS));
                                    ui.label("追加: 編集タブの「リスナー追加」ブラシでクリック");
                                    let mut remove_idx: Option<usize> = None;
                                    for (i, &(lx, ly)) in self.listeners.iter().enumerate() {
                                        ui.horizontal(|ui| {
                                            ui.label(format!("L{}: ({}, {})", i + 1, lx, ly));
                                            if self.listeners.len() > 1 && ui.button("削除").clicked() {
                                                remove_idx = Some(i);
                                            }
                                        });
                                    }
                                    if let Some(i) = remove_idx {
                                        remove_listener_req = Some(i);
                                    }

                                    ui.separator();
                                    ui.label("計算の進み方");
                                    ui.horizontal(|ui| {
                                        ui.label("ステップ/フレーム");
                                        for v in [10u32, 50, 200, 1000] {
                                            ui.selectable_value(&mut self.step_budget, v, v.to_string());
                                        }
                                    });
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
                                    if self.step_ms_ema > 0.0 && self.acoustic_steps_last_frame > 0 {
                                        let sps = self.acoustic_steps_last_frame as f32
                                            / (self.step_ms_ema / 1000.0);
                                        let mcups =
                                            (self.grid as f32 * self.grid as f32) * sps / 1e6;
                                        ui.label(format!(
                                            "スループット: {mcups:.0} MCUPS ({sps:.0} steps/s、ステップ時間からの概算)"
                                        ));
                                    }
                                }
                                }
                                Module::Wave => {
                                    ui.label("発振源とプローブ");
                                    ui.checkbox(&mut self.oscillator, "連続発振源 (音響プレビュー)");
                                    ui.add(egui::Slider::new(&mut self.osc_freq, 0.1..=5.0).text("発振 Hz"));
                                    ui.label(format!(
                                        "発振源位置: ({:.0}, {:.0})（注入ブラシでクリック）",
                                        self.source_pos.0, self.source_pos.1
                                    ));
                                    ui.label(format!(
                                        "プローブ ({}, {}): {:.4}",
                                        self.probe_pos.0, self.probe_pos.1, self.probe_value
                                    ));
                                    ui.label("プローブの波形は「解析」タブに表示されます");
                                }
                                Module::Fluid => {
                                    ui.label("Fluid には音源・リスナーの設定はありません");
                                }
                            },
                            PanelTab::Analysis => match self.module {
                                Module::Wave => {
                                    ui.label(format!(
                                        "プローブ ({}, {}): {:.4}",
                                        self.probe_pos.0, self.probe_pos.1, self.probe_value
                                    ));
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
                                Module::Acoustic => {
                                    if ui.button("解析を実行").clicked() {
                                        analyse_requested = true;
                                    }
                                    ui.label("Pulse を撃って十分減衰してから実行してください");
                                    if self.analysis_done {
                                        if let Some(t30) = self.avg_broadband.t30 {
                                            ui.label(format!("RT60 (T30) 空間平均: {t30:.2} s"));
                                        } else {
                                            ui.label("RT60 (T30): 測定不可（減衰不足）");
                                        }
                                    }
                                    ui.checkbox(&mut self.smoothing_on, "1/3オクターブ平滑化");
                                    ui.horizontal(|ui| {
                                        if ui.button("基準として保存").on_hover_text("現在の応答カーブを基準 (A/B比較) として保持").clicked() {
                                            store_ref_req = true;
                                        }
                                        if ui.button("基準を消去").clicked() {
                                            clear_ref_req = true;
                                        }
                                    });
                                    if self.reference_points.is_some() {
                                        ui.label("基準カーブ: 保存済み (橙色で重ね表示)");
                                    }
                                    if !self.freq_points.is_empty() {
                                        let (rect, _) = ui.allocate_exact_size(
                                            egui::vec2(240.0, 80.0),
                                            egui::Sense::hover(),
                                        );
                                        let painter = ui.painter_at(rect);
                                        painter.rect_filled(rect, 2.0, egui::Color32::from_gray(24));
                                        let y30 = rect.top() + rect.height() * 0.5;
                                        painter.line_segment(
                                            [egui::pos2(rect.left(), y30), egui::pos2(rect.right(), y30)],
                                            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(70)),
                                        );
                                        let to_screen = |raw: &[(f32, f32)]| -> Vec<egui::Pos2> {
                                            let disp = if self.smoothing_on {
                                                smooth_third_octave(raw)
                                            } else {
                                                raw.to_vec()
                                            };
                                            let n = (disp.len() - 1).max(1) as f32;
                                            disp.iter()
                                                .enumerate()
                                                .map(|(i, (_, db))| {
                                                    let x = rect.left() + (i as f32 / n) * rect.width();
                                                    let y = rect.top()
                                                        + ((-db.clamp(0.0, 60.0)) / 60.0) * rect.height();
                                                    egui::pos2(x, y)
                                                })
                                                .collect()
                                        };
                                        if let Some(reference) = &self.reference_points {
                                            painter.add(egui::Shape::line(
                                                to_screen(reference),
                                                egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(255, 165, 0)),
                                            ));
                                        }
                                        painter.add(egui::Shape::line(
                                            to_screen(&self.freq_points),
                                            egui::Stroke::new(1.5_f32, egui::Color32::LIGHT_BLUE),
                                        ));
                                        ui.label("周波数応答 (20 Hz – f_max, 0 ～ -60 dB、リスナー平均)");
                                    }
                                    if self.analysis_done && !self.listener_analyses.is_empty() {
                                        ui.separator();
                                        let positions: Vec<String> = self
                                            .listener_analyses
                                            .iter()
                                            .enumerate()
                                            .map(|(i, a)| format!("L{} {}", i + 1, a.pos_label))
                                            .collect();
                                        ui.label(format!("リスナー位置: {}", positions.join(" / ")));
                                        ui.label("ISO 3382 指標（広帯域）");
                                        let n_listeners = self.listener_analyses.len();
                                        egui::Grid::new("iso_metrics_grid")
                                            .num_columns(n_listeners + 2)
                                            .striped(true)
                                            .show(ui, |ui| {
                                                ui.label("指標");
                                                for i in 0..n_listeners {
                                                    ui.label(format!("L{}", i + 1));
                                                }
                                                ui.label("平均");
                                                ui.end_row();
                                                let rows: [(&str, fn(&IrMetrics) -> Option<f32>, usize); 6] = [
                                                    ("EDT [s]", |m| m.edt, 2),
                                                    ("T20 [s]", |m| m.t20, 2),
                                                    ("T30 [s]", |m| m.t30, 2),
                                                    ("C80 [dB]", |m| m.c80_db, 1),
                                                    ("D50 [%]", |m| m.d50_pct, 0),
                                                    ("Ts [ms]", |m| m.ts_ms, 0),
                                                ];
                                                for (name, get, decimals) in rows {
                                                    ui.label(name);
                                                    for a in &self.listener_analyses {
                                                        ui.label(fmt_metric(get(&a.broadband), decimals));
                                                    }
                                                    ui.label(fmt_metric(get(&self.avg_broadband), decimals));
                                                    ui.end_row();
                                                }
                                            });
                                        ui.separator();
                                        ui.label("帯域別 T30 [s] / C80 [dB]");
                                        egui::Grid::new("band_metrics_grid")
                                            .num_columns(n_listeners + 2)
                                            .striped(true)
                                            .show(ui, |ui| {
                                                ui.label("帯域");
                                                for i in 0..n_listeners {
                                                    ui.label(format!("L{}", i + 1));
                                                }
                                                ui.label("平均");
                                                ui.end_row();
                                                for (bi, band) in self.avg_bands.iter().enumerate() {
                                                    ui.label(format!("{:.0} Hz", band.center_hz));
                                                    if !band.included {
                                                        for _ in 0..n_listeners {
                                                            ui.label("対象外");
                                                        }
                                                        ui.label("対象外");
                                                    } else {
                                                        for a in &self.listener_analyses {
                                                            let cell = a
                                                                .bands
                                                                .get(bi)
                                                                .map(|b| {
                                                                    format!(
                                                                        "{} / {}",
                                                                        fmt_metric(b.metrics.t30, 2),
                                                                        fmt_metric(b.metrics.c80_db, 1)
                                                                    )
                                                                })
                                                                .unwrap_or_else(|| "—".to_string());
                                                            ui.label(cell);
                                                        }
                                                        ui.label(format!(
                                                            "{} / {}",
                                                            fmt_metric(band.metrics.t30, 2),
                                                            fmt_metric(band.metrics.c80_db, 1)
                                                        ));
                                                    }
                                                    ui.end_row();
                                                }
                                            });
                                        ui.label("対象外 = 帯域中心が f_max 以上。「—」= 測定不可（減衰不足）");
                                    }
                                }
                                Module::Fluid => {
                                    ui.label("Fluid には解析表示はありません");
                                }
                            },
                            PanelTab::Project => {
                                ui.label("プロジェクト");
                                ui.horizontal(|ui| {
                                    if ui.button("保存").on_hover_text("プロジェクトをJSONで保存").clicked() {
                                        save_project_req = true;
                                    }
                                    if ui.button("開く").on_hover_text("プロジェクトJSONを読み込む").clicked() {
                                        load_project_req = true;
                                    }
                                });
                                ui.label("形式: JSON（version 3、v0.4 の v1 と v0.5 の v2 も読み込めます）");
                                ui.separator();
                                ui.label("書き出し");
                                if ui.button("画面をPNG保存").clicked() {
                                    save_png_req = true;
                                }
                                if self.module == Module::Acoustic {
                                    ui.horizontal(|ui| {
                                        if ui.button("応答CSV").clicked() {
                                            export_csv_req = true;
                                        }
                                        if ui.button("波形WAV").clicked() {
                                            export_wav_req = true;
                                        }
                                        if ui.button("波形CSV").clicked() {
                                            export_wavecsv_req = true;
                                        }
                                    });
                                    ui.label("応答CSVには ISO 指標表とリスナー別セクションが入ります");
                                    ui.label("波形WAVはリスナー数分のチャンネルで書き出します");
                                }
                                ui.separator();
                                ui.label("トラブルシューティング");
                                ui.label("起動に失敗する場合は、exe と同じフォルダの hybrid-sim-studio.log を確認してください（書けない場合は一時フォルダ）");
                            }
                        }
                    });
                });

            // ---- Position markers over the sim view ----
            {
                let scale = window.scale_factor() as f32;
                let win_w_pt = self.config.width as f32 / scale;
                let win_h_pt = self.config.height as f32 / scale;
                let sim_w_pt = (win_w_pt - PANEL_WIDTH_POINTS).max(1.0);
                let dn = self.display_n() as f32;
                let to_screen = |gx: f32, gy: f32| -> egui::Pos2 {
                    egui::pos2(
                        PANEL_WIDTH_POINTS + (gx + 0.5) / dn * sim_w_pt,
                        (gy + 0.5) / dn * win_h_pt,
                    )
                };
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("sim_markers"),
                ));
                match self.module {
                    Module::Acoustic if self.acoustic_3d && self.view3d_mode => {
                        // v0.8 3D room view (software projection).
                        self.draw_3d_view(
                            &painter,
                            [PANEL_WIDTH_POINTS, 0.0],
                            [sim_w_pt, win_h_pt],
                        );
                    }
                    Module::Acoustic if self.acoustic_3d => {
                        // Box-tool drag preview rectangle.
                        if matches!(self.wall_tool, WallTool::BoxPlace | WallTool::BoxErase) {
                            if let (Some(a), Some(b)) = (self.drag_start, self.drag_last) {
                                let pa = to_screen(a.0, a.1);
                                let pb = to_screen(b.0, b.1);
                                let rect = egui::Rect::from_two_pos(pa, pb);
                                painter.rect(
                                    rect,
                                    0.0,
                                    egui::Color32::from_rgba_unmultiplied(255, 180, 80, 50),
                                    egui::Stroke::new(
                                        1.5_f32,
                                        egui::Color32::from_rgb(255, 180, 80),
                                    ),
                                );
                            }
                        }
                        // Markers appear on the slice they belong to
                        // (dimmed when within 2 cells of it). Source
                        // orange, listeners cyan (same as 3D view).
                        let draw_marker = |x: u32, y: u32, z: u32, label: &str, color: egui::Color32| {
                            let (u, v, w) = self.slice_plane.from_xyz(x, y, z);
                            let dist = (w as i32 - self.slice_index as i32).abs();
                            if dist > 2 {
                                return;
                            }
                            let p = to_screen(u as f32, v as f32);
                            let (radius, col) = if dist == 0 {
                                (7.0, color)
                            } else {
                                (4.0, egui::Color32::from_gray(150))
                            };
                            painter.circle_stroke(p, radius, egui::Stroke::new(2.0_f32, col));
                            painter.text(
                                p + egui::vec2(9.0, -6.0),
                                egui::Align2::LEFT_CENTER,
                                label,
                                egui::FontId::proportional(12.0),
                                col,
                            );
                        };
                        draw_marker(
                            self.source3d.0 as u32,
                            self.source3d.1 as u32,
                            self.source3d.2 as u32,
                            "S",
                            egui::Color32::from_rgb(255, 150, 40),
                        );
                        for (i, &(lx, ly, lz)) in self.listeners3d.iter().enumerate() {
                            draw_marker(
                                lx,
                                ly,
                                lz,
                                &format!("L{}", i + 1),
                                egui::Color32::from_rgb(60, 220, 235),
                            );
                        }
                        // Live coordinates while dragging a marker.
                        if let Some(id) = self.drag_marker {
                            if let Some((x, y)) = self.slice_marker_pt(window, id) {
                                let m = cell_centre_m(
                                    self.marker_cell(id),
                                    self.room_dims(),
                                    self.grid3d,
                                );
                                painter.text(
                                    egui::pos2(x, y - 18.0),
                                    egui::Align2::CENTER_CENTER,
                                    format!("x {:.2} / y {:.2} / z {:.2} m", m[0], m[1], m[2]),
                                    egui::FontId::proportional(12.0),
                                    egui::Color32::WHITE,
                                );
                            }
                        }
                    }
                    Module::Acoustic => {
                        let s = to_screen(self.source_pos.0, self.source_pos.1);
                        painter.circle_stroke(s, 7.0, egui::Stroke::new(2.0_f32, egui::Color32::YELLOW));
                        painter.text(
                            s + egui::vec2(9.0, -6.0),
                            egui::Align2::LEFT_CENTER,
                            "S",
                            egui::FontId::proportional(12.0),
                            egui::Color32::YELLOW,
                        );
                        for (i, &(lx, ly)) in self.listeners.iter().enumerate() {
                            let p = to_screen(lx as f32, ly as f32);
                            painter.circle_stroke(p, 7.0, egui::Stroke::new(2.0_f32, egui::Color32::LIGHT_GREEN));
                            painter.text(
                                p + egui::vec2(9.0, -6.0),
                                egui::Align2::LEFT_CENTER,
                                format!("{}", i + 1),
                                egui::FontId::proportional(12.0),
                                egui::Color32::LIGHT_GREEN,
                            );
                        }
                    }
                    Module::Wave => {
                        let p = to_screen(self.probe_pos.0 as f32, self.probe_pos.1 as f32);
                        painter.circle_stroke(p, 7.0, egui::Stroke::new(2.0_f32, egui::Color32::LIGHT_GREEN));
                        if self.oscillator {
                            let s = to_screen(self.source_pos.0, self.source_pos.1);
                            painter.circle_stroke(s, 7.0, egui::Stroke::new(2.0_f32, egui::Color32::YELLOW));
                        }
                    }
                    Module::Fluid => {
                        // Emitter markers: dye-coloured ring + jet
                        // direction tick; the selected emitter gets
                        // a larger white ring. Disabled emitters are
                        // drawn dimmed.
                        for (i, e) in self.emitters.iter().enumerate() {
                            let p = to_screen(e.x, e.y);
                            let col = if e.enabled {
                                egui::Color32::from_rgb(
                                    (e.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                                    (e.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                                    (e.color[2].clamp(0.0, 1.0) * 255.0) as u8,
                                )
                            } else {
                                egui::Color32::from_gray(120)
                            };
                            let radius = if i == self.selected_emitter { 9.0 } else { 6.0 };
                            painter.circle_stroke(p, radius, egui::Stroke::new(2.0_f32, col));
                            let (dx, dy) = e.dir();
                            painter.line_segment(
                                [p, p + egui::vec2(dx * 16.0, dy * 16.0)],
                                egui::Stroke::new(2.0_f32, col),
                            );
                            painter.text(
                                p + egui::vec2(11.0, -6.0),
                                egui::Align2::LEFT_CENTER,
                                format!("E{}", i + 1),
                                egui::FontId::proportional(12.0),
                                col,
                            );
                        }
                    }
                }
            }
        });
        self.egui_state
            .handle_platform_output(window, full_output.platform_output);

        if let Some(g) = new_grid {
            self.rebuild_grid(g);
        }
        if let Some(m) = new_mode {
            self.apply_mode(m);
        }
        if (self.room_width_m - room_width_before).abs() > f32::EPSILON
            || (self.room_height_m - room_height_before).abs() > f32::EPSILON
            || (self.room_depth_m - room_depth_before).abs() > f32::EPSILON
        {
            // dt changed: recorded history no longer matches the sample
            // rate, so the acoustic run starts over.
            self.reset_requested = true;
        }
        if self.grid3d != grid3d_before {
            self.reset_3d_state();
            self.status_msg = format!("3Dグリッドを {}^3 に変更しました", self.grid3d);
        }
        if self.acoustic_3d != dimension_before {
            self.sync_listeners();
            self.reset_requested = true;
            self.status_msg = if self.acoustic_3d {
                "3D音響モードに切り替えました".to_string()
            } else {
                "2D音響モードに切り替えました".to_string()
            };
            if self.acoustic_3d
                && self.acoustic3d.is_none()
                && self.mode != ComputeMode::Cpu
                && !(self.software_adapter && self.mode == ComputeMode::Auto)
            {
                // Attempt 3D GPU creation even when grid == grid3d
                // and the display texture size does not change.
                self.rebuild_display();
            }
        }
        // Display texture must match the active sim's output size.
        if self.display_size != self.display_n() {
            self.rebuild_display();
        }
        if extrude_req {
            self.extrude_2d_to_3d();
        }
        if fire_pulse {
            self.pulse_pending = true;
        }
        if analyse_requested {
            self.run_analysis();
        }
        // v0.4 dialog actions.
        if save_project_req {
            self.save_project_dialog();
        }
        if load_project_req {
            self.load_project_dialog();
        }
        if save_png_req {
            self.save_png_dialog();
        }
        if export_csv_req {
            self.export_response_csv_dialog();
        }
        if export_wav_req {
            self.export_waveform_wav_dialog();
        }
        if export_wavecsv_req {
            self.export_waveform_csv_dialog();
        }
        if store_ref_req {
            if self.freq_points.is_empty() {
                self.status_msg = "基準にする応答がありません（先に解析を実行してください）".to_string();
            } else {
                self.reference_points = Some(self.freq_points.clone());
                self.status_msg = "現在の応答を基準として保存しました".to_string();
            }
        }
        if clear_ref_req {
            self.reference_points = None;
            self.status_msg = "基準カーブを消去しました".to_string();
        }
        if clear_walls_req {
            for v in &mut self.obstacles {
                *v = 0.0;
            }
            for v in &mut self.material_map {
                *v = 0;
            }
            for v in &mut self.voxels {
                *v = 0;
            }
            self.obstacles_dirty = true;
            self.materials_dirty = true;
            self.voxels_dirty = true;
            self.status_msg = "壁を全消去しました".to_string();
        }
        if let Some(i) = remove_listener_req {
            if self.acoustic_3d {
                if self.listeners3d.len() > 1 && i < self.listeners3d.len() {
                    self.listeners3d.remove(i);
                    self.sync_listeners();
                    self.reset_requested = true;
                    self.status_msg = format!("リスナー {} を削除しました", i + 1);
                }
            } else if self.listeners.len() > 1 && i < self.listeners.len() {
                self.listeners.remove(i);
                self.sync_listeners();
                self.reset_requested = true;
                self.status_msg = format!("リスナー {} を削除しました", i + 1);
            }
        }
        if self.module != module_before && self.active_backend() == Backend::Cpu {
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

        // Boundary-data rebuild triggers (v0.7): 2D bytes depend on
        // obstacles + material map + outer material; 3D bytes on
        // voxels + face materials. Material-table edits (custom
        // alphas) only re-upload the table, but rebuilding the
        // bytes then is harmless and keeps the triggers simple.
        let boundary2d_changed = self.obstacles_dirty || self.materials_dirty;
        let boundary3d_changed = self.voxels_dirty || self.materials_dirty;
        if self.obstacles_dirty {
            if let Some(w) = &self.wave {
                w.upload_obstacles(&self.queue, &self.obstacles);
            }
            if let Some(f) = &self.fluid {
                f.upload_obstacles(&self.queue, &self.obstacles);
            }
            self.cpu_wave.set_obstacles(&self.obstacles);
            self.cpu_fluid.set_obstacles(&self.obstacles);
            self.cpu_acoustic.set_obstacles(&self.obstacles);
            self.obstacles_dirty = false;
        }
        if self.materials_dirty {
            if let Some(a) = &self.acoustic {
                a.upload_materials(&self.queue, &self.material_table());
            }
            if let Some(a3) = &self.acoustic3d {
                a3.upload_materials(&self.queue, &self.material_table());
            }
            self.cpu_acoustic
                .set_materials(self.material_table(), self.outer_material);
            self.cpu_acoustic.set_material_map(&self.material_map);
            self.cpu_acoustic3d
                .set_materials(self.material_table(), self.face_materials);
            self.materials_dirty = false;
        }
        let voxels_changed = self.voxels_dirty;
        if self.voxels_dirty {
            if let Some(a3) = &self.acoustic3d {
                a3.upload_voxels(&self.queue, &self.voxels);
            }
            self.cpu_acoustic3d.set_voxels(&self.voxels);
            self.voxels_dirty = false;
        }
        if boundary2d_changed {
            if let Some(a) = &self.acoustic {
                let bytes = boundary_bytes_2d(
                    &self.obstacles,
                    &self.material_map,
                    self.outer_material,
                    self.grid,
                    self.grid,
                );
                a.upload_boundary(&self.queue, &bytes);
            }
        }
        if boundary3d_changed {
            if let Some(a3) = &self.acoustic3d {
                let bytes =
                    boundary_bytes_3d(&self.voxels, &self.face_materials, self.grid3d);
                a3.upload_boundary(&self.queue, &bytes);
            }
        }
        if self.particles_reset {
            self.cpu_fluid.reset_particles(self.particle_count as usize);
            if let Some(f) = &self.fluid {
                f.reset_particles(&self.queue);
            }
            self.particles_reset = false;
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
            if let Some(a3) = &self.acoustic3d {
                a3.clear(&mut encoder);
            }
            self.cpu_wave.clear();
            self.cpu_fluid.clear();
            self.cpu_acoustic.clear();
            self.cpu_acoustic3d.clear();
            self.reset_acoustic_state();
            self.fluid_sim_time = 0.0;
            self.reset_requested = false;
            if self.active_backend() == Backend::Cpu {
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
        let use_gpu = self.active_backend() == Backend::Gpu;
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
                    // Emitters inject every step and substep (v0.7);
                    // the manual splat only on the first substep.
                    p.set_emitters(&self.emitters);
                    p.emitter_sim_time = self.fluid_sim_time;
                    self.cpu_fluid.step(&p, self.fluid_jacobi);
                    self.fluid_sim_time += p.dt;
                    if self.particles_on {
                        self.cpu_fluid.advect_particles(p.dt, self.particle_lifetime);
                    }
                    if self.fluid_substeps > 1 {
                        // Substeps 2+: no new splat, just advance the field.
                        let mut p2 = p;
                        p2.splat_active = 0.0;
                        for _ in 1..self.fluid_substeps {
                            p2.emitter_sim_time = self.fluid_sim_time;
                            self.cpu_fluid.step(&p2, self.fluid_jacobi);
                            self.fluid_sim_time += p2.dt;
                            if self.particles_on {
                                self.cpu_fluid.advect_particles(p2.dt, self.particle_lifetime);
                            }
                        }
                    }
                }
                Module::Acoustic => {
                    let steps = if was_single_step { 1 } else { self.step_budget };
                    self.acoustic_steps_last_frame = steps;
                    if self.acoustic_3d {
                        let g = self.acoustic_grid3d();
                        for _ in 0..steps {
                            let mut p = Acoustic3dParams::default();
                            p.n = self.grid3d;
                            p.coef_x = g.coef_x;
                            p.coef_y = g.coef_y;
                            p.coef_z = g.coef_z;
                            p.filter_k = boundary_filter_k(g.dt_s);
                            p.listener_count = self.listeners3d.len() as u32;
                            for (i, &(lx, ly, lz)) in self.listeners3d.iter().enumerate() {
                                p.set_listener(i, lx, ly, lz);
                            }
                            p.step_index = self.acoustic_steps as u32;
                            p.slice_plane = self.slice_plane.index();
                            p.slice_index = self.slice_index;
                            if self.pulse_pending {
                                p.inject_x = self.source3d.0;
                                p.inject_y = self.source3d.1;
                                p.inject_z = self.source3d.2;
                                p.inject_strength = 2.0;
                                p.inject_radius = 3.0;
                                self.pulse_pending = false;
                            }
                            if self.acoustic_source == AcousticSource::Sine {
                                let phase = std::f32::consts::TAU
                                    * self.sine_freq_hz
                                    * self.acoustic_sim_time as f32;
                                p.osc_value = phase.sin() * 0.9;
                                p.osc_x = self.source3d.0;
                                p.osc_y = self.source3d.1;
                                p.osc_z = self.source3d.2;
                                p.osc_radius = 3.0;
                            }
                            self.cpu_acoustic3d.step(&p);
                            for (i, &(lx, ly, lz)) in self.listeners3d.iter().enumerate() {
                                let v = self.cpu_acoustic3d.probe(lx, ly, lz);
                                if let Some(h) = self.acoustic_histories.get_mut(i) {
                                    h.push(v);
                                }
                                if i == 0 {
                                    self.probe_value = v;
                                }
                            }
                            self.acoustic_steps += 1;
                            self.acoustic_sim_time += g.dt_s as f64;
                        }
                    } else {
                        let ag = self.acoustic_grid();
                        for _ in 0..steps {
                            let mut p = AcousticParams::default();
                            p.width = self.grid;
                            p.height = self.grid;
                            p.coef_x = ag.coef_x;
                            p.coef_y = ag.coef_y;
                            p.filter_k = boundary_filter_k(ag.dt_s);
                            p.listener_count = self.listeners.len() as u32;
                            for (i, &(lx, ly)) in self.listeners.iter().enumerate() {
                                p.set_listener(i, lx, ly);
                            }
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
                            // Record every listener (CPU: direct array reads).
                            for (i, &(lx, ly)) in self.listeners.iter().enumerate() {
                                let v = self.cpu_acoustic.probe(lx, ly);
                                if let Some(h) = self.acoustic_histories.get_mut(i) {
                                    h.push(v);
                                }
                                if i == 0 {
                                    self.probe_value = v;
                                }
                            }
                            self.acoustic_steps += 1;
                            self.acoustic_sim_time += ag.dt_s as f64;
                        }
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
                    // Tracer particles (v0.5): the frame counter feeds
                    // the respawn hash and advances once per step.
                    p.particle_count = if self.particles_on {
                        self.particle_count
                    } else {
                        0
                    };
                    p.particle_lifetime = self.particle_lifetime;
                    p.particle_color_mode = if self.particle_color_speed { 1 } else { 0 };
                    // Emitters inject every step and substep (v0.7).
                    p.set_emitters(&self.emitters);
                    // use_gpu guarantees the Fluid GPU sim exists here.
                    if let Some(fluid) = self.fluid.as_mut() {
                        p.particle_frame = self.particle_frame;
                        self.particle_frame = self.particle_frame.wrapping_add(1);
                        p.emitter_sim_time = self.fluid_sim_time;
                        fluid.step(&self.queue, &mut encoder, &p, self.fluid_jacobi);
                        self.fluid_sim_time += p.dt;
                        if self.fluid_substeps > 1 {
                            let mut p2 = p;
                            p2.splat_active = 0.0;
                            for _ in 1..self.fluid_substeps {
                                p2.particle_frame = self.particle_frame;
                                self.particle_frame = self.particle_frame.wrapping_add(1);
                                p2.emitter_sim_time = self.fluid_sim_time;
                                fluid.step(&self.queue, &mut encoder, &p2, self.fluid_jacobi);
                                self.fluid_sim_time += p2.dt;
                            }
                        }
                    }
                }
                Module::Acoustic => {
                    let steps = if was_single_step { 1 } else { self.step_budget };
                    self.acoustic_steps_last_frame = steps;
                    // use_gpu guarantees the active dimension's GPU sim
                    // exists here. The shader records the listener
                    // sample every step into the on-device history
                    // ring buffer.
                    if self.acoustic_3d {
                        let g = self.acoustic_grid3d();
                        for _ in 0..steps {
                            let mut p = Acoustic3dParams::default();
                            p.n = self.grid3d;
                            p.coef_x = g.coef_x;
                            p.coef_y = g.coef_y;
                            p.coef_z = g.coef_z;
                            p.filter_k = boundary_filter_k(g.dt_s);
                            p.listener_count = self.listeners3d.len() as u32;
                            for (i, &(lx, ly, lz)) in self.listeners3d.iter().enumerate() {
                                p.set_listener(i, lx, ly, lz);
                            }
                            p.step_index = self.acoustic_steps as u32;
                            p.slice_plane = self.slice_plane.index();
                            p.slice_index = self.slice_index;
                            if self.pulse_pending {
                                p.inject_x = self.source3d.0;
                                p.inject_y = self.source3d.1;
                                p.inject_z = self.source3d.2;
                                p.inject_strength = 2.0;
                                p.inject_radius = 3.0;
                                self.pulse_pending = false;
                            }
                            if self.acoustic_source == AcousticSource::Sine {
                                let phase = std::f32::consts::TAU
                                    * self.sine_freq_hz
                                    * self.acoustic_sim_time as f32;
                                p.osc_value = phase.sin() * 0.9;
                                p.osc_x = self.source3d.0;
                                p.osc_y = self.source3d.1;
                                p.osc_z = self.source3d.2;
                                p.osc_radius = 3.0;
                            }
                            if let Some(ac) = self.acoustic3d.as_mut() {
                                ac.step(&self.queue, &mut encoder, &p);
                            }
                            self.acoustic_steps += 1;
                            self.acoustic_sim_time += g.dt_s as f64;
                        }
                        if self.probe_pending.is_none() && self.frame_index % 15 == 0 {
                            if let Some(ac) = self.acoustic3d.as_ref() {
                                if let Some(&(lx, ly, lz)) = self.listeners3d.first() {
                                    let idx = voxel_index(self.grid3d, lx, ly, lz) as u64;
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
                    } else {
                        let ag = self.acoustic_grid();
                        for _ in 0..steps {
                            let mut p = AcousticParams::default();
                            p.width = self.grid;
                            p.height = self.grid;
                            p.coef_x = ag.coef_x;
                            p.coef_y = ag.coef_y;
                            p.filter_k = boundary_filter_k(ag.dt_s);
                            p.listener_count = self.listeners.len() as u32;
                            for (i, &(lx, ly)) in self.listeners.iter().enumerate() {
                                p.set_listener(i, lx, ly);
                            }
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
            }
        } else if self.module == Module::Fluid {
            // Keep the display texture fresh even when paused (dye buffer -> texture).
            let mut p = FluidParams::default();
            p.width = self.grid;
            p.height = self.grid;
            // A zero-force step would still advect; instead do nothing when paused.
            let _ = &mut p;
        }
        // 3D slice refresh: while stepping, the step shader writes
        // the slice; while paused, redraw it explicitly so slice
        // changes and wall edits show immediately.
        if self.module == Module::Acoustic && self.acoustic_3d {
            let key = Some((self.slice_plane, self.slice_index));
            if use_gpu {
                if !do_step {
                    if let Some(ac) = self.acoustic3d.as_ref() {
                        ac.draw_slice(&self.queue, &mut encoder, self.slice_plane, self.slice_index);
                    }
                }
                self.slice_drawn = key;
            } else if self.slice_drawn != key || voxels_changed {
                self.upload_cpu_display();
                self.slice_drawn = key;
            }
        }
        // GPU pressure planes for the 3D view (v0.8): extract the
        // three planes through the source and copy them to staging
        // for async readback into egui textures. Skipped while a
        // previous readback is still in flight.
        if self.in_acoustic_3d()
            && self.view3d_mode
            && self.show_pressure3d
            && use_gpu
            && self.pressure_pending.is_none()
        {
            self.ensure_pressure_staging();
            if let (Some(ac), Some(staging)) = (&self.acoustic3d, &self.pressure_staging) {
                let source = (
                    self.source3d.0.round() as u32,
                    self.source3d.1.round() as u32,
                    self.source3d.2.round() as u32,
                );
                ac.dispatch_pressure_planes(
                    &self.queue,
                    &mut encoder,
                    source,
                    staging,
                    Self::pressure_padded_row(self.grid3d),
                );
                self.pressure_copy_encoded = true;
            }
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
        if self.pressure_copy_encoded {
            self.pressure_copy_encoded = false;
            if let Some(staging) = &self.pressure_staging {
                let (tx, rx) = channel();
                for (plane, buf) in staging.iter().enumerate() {
                    let tx = tx.clone();
                    buf.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                        let _ = tx.send((plane, result.is_ok()));
                    });
                }
                self.pressure_pending = Some((rx, self.grid3d));
                self.pressure_map_results.clear();
            }
        }
        if !self.first_frame_logged {
            self.first_frame_logged = true;
            crate::log::log(&format!(
                "first frame rendered (backend={:?}, active_backend={:?}, module={:?})",
                self.backend,
                self.active_backend(),
                self.module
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

/// A GPU sim that can independently fall back to its CPU solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuModule {
    Wave,
    Fluid,
    Acoustic2d,
    Acoustic3d,
}

impl GpuModule {
    fn label(self) -> &'static str {
        match self {
            GpuModule::Wave => "Wave",
            GpuModule::Fluid => "Fluid",
            GpuModule::Acoustic2d => "Acoustic 2D",
            GpuModule::Acoustic3d => "Acoustic 3D",
        }
    }
}

/// One module's GPU creation failure, with a short panel message.
/// The full wgpu error is written to the log at creation time.
struct GpuModuleError {
    module: GpuModule,
    message: String,
}

/// The GPU sims, each fault-isolated (see create_gpu_sims).
struct GpuSims {
    wave: Option<WaveSim>,
    fluid: Option<FluidSim>,
    acoustic: Option<AcousticSim>,
    acoustic3d: Option<Acoustic3dSim>,
    errors: Vec<GpuModuleError>,
}

impl GpuSims {
    fn error_messages(&self) -> Vec<String> {
        self.errors.iter().map(|e| e.message.clone()).collect()
    }
}

/// Shorten a wgpu creation error for the panel. The full error
/// stays in hybrid-sim-studio.log; the panel only needs to say
/// which module fell back to CPU and the broad reason.
fn short_gpu_error(module: GpuModule, error: &wgpu::Error) -> String {
    let text = error.to_string();
    let reason = if text.contains("Too many bindings of type StorageBuffers")
        || text.contains("max_storage_buffers_per_shader_stage")
    {
        "storage buffer上限不足".to_string()
    } else if text.contains("max_storage_buffer_binding_size")
        || text.contains("max_buffer_size")
    {
        "バッファサイズ上限不足".to_string()
    } else if matches!(error, wgpu::Error::OutOfMemory { .. }) {
        "GPUメモリ不足".to_string()
    } else {
        let first = text
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("GPU初期化失敗");
        let mut short: String = first.chars().take(100).collect();
        if first.chars().count() > 100 {
            short.push('…');
        }
        short
    };
    format!(
        "{}はCPUで実行（GPU初期化失敗: {}）",
        module.label(),
        reason
    )
}

/// Create the GPU sims with validation fault isolation: each sim is built
/// inside its own error scope; a validation error discards only that sim
/// and returns a per-module message. Successful modules keep using GPU;
/// failed modules use their CPU solvers.
async fn create_gpu_sims(
    device: &wgpu::Device,
    grid: u32,
    grid3d: u32,
    dim3d: bool,
    display_view: &wgpu::TextureView,
) -> GpuSims {
    let mut errors: Vec<GpuModuleError> = Vec::new();

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let wave = WaveSim::new(device, grid, grid, display_view);
    device.poll(wgpu::Maintain::Wait);
    let wave = match device.pop_error_scope().await {
        Some(e) => {
            crate::log::log(&format!("GPU WaveSim creation FAILED: {e}"));
            errors.push(GpuModuleError {
                module: GpuModule::Wave,
                message: short_gpu_error(GpuModule::Wave, &e),
            });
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
            errors.push(GpuModuleError {
                module: GpuModule::Fluid,
                message: short_gpu_error(GpuModule::Fluid, &e),
            });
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
            errors.push(GpuModuleError {
                module: GpuModule::Acoustic2d,
                message: short_gpu_error(GpuModule::Acoustic2d, &e),
            });
            None
        }
        None => Some(acoustic),
    };

    // The 3D sim writes a grid3d-sized slice into the display
    // texture, so it is only created while the 3D mode is active
    // (when the display texture is grid3d-sized). Buffer sizes at
    // 256^3 can exceed a small iGPU's limits; fault isolation
    // turns that into a CPU fallback for the 3D mode.
    let acoustic3d = if dim3d {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sim = Acoustic3dSim::new(device, grid3d, display_view);
        device.poll(wgpu::Maintain::Wait);
        match device.pop_error_scope().await {
            Some(e) => {
                crate::log::log(&format!("GPU Acoustic3dSim creation FAILED: {e}"));
                errors.push(GpuModuleError {
                    module: GpuModule::Acoustic3d,
                    message: short_gpu_error(GpuModule::Acoustic3d, &e),
                });
                None
            }
            None => Some(sim),
        }
    } else {
        None
    };

    GpuSims {
        wave,
        fluid,
        acoustic,
        acoustic3d,
        errors,
    }
}

/// Blocking wrapper around create_gpu_sims for the (non-async) UI paths:
/// backend switches and grid rebuilds. Safe because create_gpu_sims polls
/// the device with Maintain::Wait before awaiting each pop_error_scope.
fn create_gpu_sims_blocking(
    device: &wgpu::Device,
    grid: u32,
    grid3d: u32,
    dim3d: bool,
    display_view: &wgpu::TextureView,
) -> GpuSims {
    pollster::block_on(create_gpu_sims(device, grid, grid3d, dim3d, display_view))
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
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Format an optional metric for the panel tables ("—" = 測定不可).
fn fmt_metric(v: Option<f32>, decimals: usize) -> String {
    match v {
        Some(x) => format!("{x:.decimals$}"),
        None => "—".to_string(),
    }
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
    // CLI flags (v0.7): --cpu forces the CPU solvers (rendering
    // still uses the best available adapter, including software
    // rendering — the legacy-GPU path, e.g. Radeon HD 4850);
    // --gpu prefers GPU compute. Default is Auto. Unknown flags
    // are ignored.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let initial_mode = if args.iter().any(|a| a == "--cpu") {
        ComputeMode::Cpu
    } else if args.iter().any(|a| a == "--gpu") {
        ComputeMode::Gpu
    } else {
        ComputeMode::Auto
    };
    crate::log::log(&format!("CLI args: {args:?} -> initial mode {initial_mode:?}"));
    let event_loop = winit::event_loop::EventLoop::new().expect("event loop");
    let window = Arc::new(
        winit::window::WindowBuilder::new()
            .with_title(concat!("Hybrid Sim Studio v", env!("CARGO_PKG_VERSION")))
            .with_inner_size(winit::dpi::LogicalSize::new(1100.0, 760.0))
            .build(&event_loop)
            .expect("window"),
    );
    crate::log::log("window created (winit)");
    let mut app = pollster::block_on(App::new(window.clone(), initial_mode));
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
                    let pressed = state == winit::event::ElementState::Pressed;
                    match button {
                        winit::event::MouseButton::Left => {
                            app.mouse_down = pressed;
                            if !app.mouse_down {
                                app.prev_grid_pos = None;
                            }
                        }
                        // Right/middle drag pans the 3D view (v0.8).
                        winit::event::MouseButton::Right => {
                            app.mouse_right_down = pressed;
                        }
                        winit::event::MouseButton::Middle => {
                            app.mouse_mid_down = pressed;
                        }
                        _ => {}
                    }
                }
                winit::event::WindowEvent::ModifiersChanged(modifiers) => {
                    app.shift_down = modifiers.state().shift_key();
                }
                winit::event::WindowEvent::MouseWheel { delta, .. } => {
                    // Accumulated in lines; consumed by the 3D view
                    // zoom / slice marker depth (v0.8). egui also
                    // receives the event for panel scrolling.
                    app.wheel_delta += match delta {
                        winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                        winit::event::MouseScrollDelta::PixelDelta(p) => {
                            (p.y / 40.0) as f32
                        }
                    };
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

#[cfg(test)]
mod tests {
    use super::*;

    fn storage_binding_count(shader: &str) -> usize {
        shader.matches("var<storage").count()
    }

    #[test]
    fn acoustic_shaders_fit_requested_storage_buffer_limit() {
        // Regression guard for v0.7.0: downlevel defaults allowed
        // only four storage buffers per shader stage, while both
        // acoustic shaders bind seven, so Acoustic GPU creation
        // failed validation and silently fell back to CPU.
        assert!(MAX_STORAGE_BUFFERS_NEEDED >= 7);
        for (name, shader) in [
            ("acoustic.wgsl", include_str!("shaders/acoustic.wgsl")),
            (
                "acoustic3d.wgsl",
                include_str!("shaders/acoustic3d.wgsl"),
            ),
        ] {
            let count = storage_binding_count(shader);
            assert_eq!(count, 7, "{name} storage binding count changed");
            assert!(
                count <= MAX_STORAGE_BUFFERS_NEEDED as usize,
                "{name} binds {count} storage buffers, above the requested limit {}",
                MAX_STORAGE_BUFFERS_NEEDED
            );
        }
    }

    #[test]
    fn required_limits_raise_storage_buffers_and_clamp_to_adapter() {
        let mut adapter = wgpu::Limits::default();
        adapter.max_storage_buffers_per_shader_stage = 16;
        let required = required_device_limits(&adapter);
        assert_eq!(
            required.max_storage_buffers_per_shader_stage,
            MAX_STORAGE_BUFFERS_NEEDED
        );
        assert!(
            required.max_storage_buffer_binding_size
                >= MAX_STORAGE_BUFFER_BINDING_SIZE_NEEDED
        );
        assert!(required.max_buffer_size >= MAX_BUFFER_SIZE_NEEDED);
        assert!(
            required.max_compute_workgroup_storage_size
                >= MAX_COMPUTE_WORKGROUP_STORAGE_SIZE_NEEDED
        );
        assert!(
            required.max_compute_invocations_per_workgroup
                >= MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP_NEEDED
        );

        // A genuinely limited adapter must still be able to create
        // a device; only the modules needing more fall back to CPU.
        adapter.max_storage_buffers_per_shader_stage = 4;
        adapter.max_storage_buffer_binding_size = 32 * 1024 * 1024;
        adapter.max_buffer_size = 32 * 1024 * 1024;
        let required = required_device_limits(&adapter);
        assert_eq!(required.max_storage_buffers_per_shader_stage, 4);
        assert_eq!(
            required.max_storage_buffer_binding_size,
            adapter.max_storage_buffer_binding_size
        );
        assert_eq!(required.max_buffer_size, adapter.max_buffer_size);
    }
}
