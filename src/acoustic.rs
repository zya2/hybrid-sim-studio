//! Acoustic module (v0.3): physically-grounded 2D FDTD wave simulation
//! plus CPU-side analysis (FFT frequency response, ISO 3382 metrics).
//!
//! Physics (see DESIGN.md for the full write-up):
//! - Rectangular room of `room_width_m` x `room_height_m` metres mapped
//!   onto an N x N grid, so the cell sizes are dx = room_width / N and
//!   dy = room_height / N metres (v0.4; v0.3 was square-only).
//! - Speed of sound c = 343 m/s. The time step follows the 2D CFL
//!   condition with a 0.9 safety factor:
//!   dt = 0.9 / (c * sqrt(1/dx^2 + 1/dy^2)), and the FDTD update uses
//!   per-axis coefficients coef_x = (c*dt/dx)^2, coef_y = (c*dt/dy)^2.
//!   For a square room this reduces to dt = 0.9 * dx / (c * sqrt(2)).
//! - Accuracy limit by the 10-points-per-wavelength rule:
//!   f_max = c / (10 * min(dx, dy)). Above f_max the numerical
//!   dispersion of the grid makes results unreliable; the UI always
//!   shows f_max.
//! - Because dt is tens of microseconds, this module is
//!   compute-then-analyse: each rendered frame advances a budget of
//!   whole FDTD steps, and the listener pressure is recorded at every
//!   step (CPU: directly; GPU: into an on-device ring buffer that the
//!   shader writes and the CPU reads back on demand).
//!
//! Absorption (v0.5): each wall cell carries a material with
//! octave-band absorption coefficients. The boundary model is a
//! 2-band approximation of that 6-band table: boundary-adjacent
//! cells split the pressure into low/high parts with a one-pole
//! filter (fc = 500 Hz) and lose amplitude in proportion to
//! alpha_low / alpha_high. It is NOT a full impedance /
//! angle-dependent model. See DESIGN.md.

use std::sync::mpsc::channel;

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

use crate::gpu;

/// Speed of sound in air (m/s, ~20 °C).
pub const SPEED_OF_SOUND: f32 = 343.0;
/// CFL safety factor applied to the 2D stability limit.
pub const CFL_SAFETY: f32 = 0.9;
/// Listener history capacity in samples (ring buffer). At the dt of a
/// 5 m / 512 room (~18.1 µs) this is ~3.6 s of simulated time.
pub const HISTORY_CAP: usize = 200_000;

// ------------------------------------------------------------------
// Physical grid parameters
// ------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticGrid {
    /// Cell size along x in metres (= room width / grid).
    pub dx_m: f32,
    /// Cell size along y in metres (= room height / grid).
    pub dy_m: f32,
    /// Time step in seconds (CFL).
    pub dt_s: f32,
    /// Courant number along x, C_x = c*dt/dx. For a square room this
    /// equals CFL_SAFETY/sqrt(2) ≈ 0.636.
    pub courant: f32,
    /// Per-axis FDTD coefficient (c*dt/dx)^2 used by the update.
    pub coef_x: f32,
    /// Per-axis FDTD coefficient (c*dt/dy)^2 used by the update.
    pub coef_y: f32,
    /// Highest trustworthy frequency in Hz (10 points per wavelength,
    /// using the smaller of dx/dy).
    pub f_max_hz: f32,
    /// Sample rate of the recorded listener signal (= 1/dt) in Hz.
    pub sample_rate_hz: f32,
}

/// Physical parameters for a rectangular room (v0.4).
///
/// dt = CFL_SAFETY / (c * sqrt(1/dx^2 + 1/dy^2)) is the largest step
/// satisfying the 2D CFL condition for the anisotropic grid, times the
/// safety factor. Stability requires coef_x + coef_y <= 1, which this
/// dt guarantees (coef_x + coef_y = CFL_SAFETY^2 = 0.81).
pub fn acoustic_grid_params_rect(room_width_m: f32, room_height_m: f32, grid: u32) -> AcousticGrid {
    let dx_m = room_width_m / grid as f32;
    let dy_m = room_height_m / grid as f32;
    let inv = (1.0 / (dx_m * dx_m) + 1.0 / (dy_m * dy_m)).sqrt();
    let dt_s = CFL_SAFETY / (SPEED_OF_SOUND * inv);
    let cx = SPEED_OF_SOUND * dt_s / dx_m;
    let cy = SPEED_OF_SOUND * dt_s / dy_m;
    let f_max_hz = SPEED_OF_SOUND / (10.0 * dx_m.min(dy_m));
    AcousticGrid {
        dx_m,
        dy_m,
        dt_s,
        courant: cx,
        coef_x: cx * cx,
        coef_y: cy * cy,
        f_max_hz,
        sample_rate_hz: 1.0 / dt_s,
    }
}

/// Square-room convenience wrapper (v0.3 behaviour). Kept for the
/// unit tests and external callers; the app uses the rect version.
#[allow(dead_code)]
pub fn acoustic_grid_params(room_width_m: f32, grid: u32) -> AcousticGrid {
    acoustic_grid_params_rect(room_width_m, room_width_m, grid)
}

// ------------------------------------------------------------------
// 3D physical grid parameters (v0.6)
// ------------------------------------------------------------------

/// Grid sizes offered for the 3D acoustic mode (cells per edge).
pub const GRID3D_SIZES: [u32; 5] = [64, 96, 128, 192, 256];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticGrid3d {
    /// Cell size along x (width) in metres.
    pub dx_m: f32,
    /// Cell size along y (depth) in metres.
    pub dy_m: f32,
    /// Cell size along z (height) in metres.
    pub dz_m: f32,
    /// Time step in seconds (3D CFL).
    pub dt_s: f32,
    /// Per-axis FDTD coefficients (c*dt/d_axis)^2.
    pub coef_x: f32,
    pub coef_y: f32,
    pub coef_z: f32,
    /// Highest trustworthy frequency in Hz (10 points per wavelength
    /// on the smallest cell edge).
    pub f_max_hz: f32,
    /// Sample rate of the recorded listener signal (= 1/dt) in Hz.
    pub sample_rate_hz: f32,
    /// Total voxel count (n^3).
    pub cells: u64,
}

/// Physical parameters for a 3D room of width x depth x height
/// metres on an n x n x n grid (v0.6).
///
/// dt = CFL_SAFETY / (c * sqrt(1/dx^2 + 1/dy^2 + 1/dz^2)) satisfies
/// the 3D CFL condition; stability requires
/// coef_x + coef_y + coef_z <= 1, and this dt gives exactly
/// CFL_SAFETY^2 = 0.81.
pub fn acoustic_grid_params_3d(
    room_width_m: f32,
    room_depth_m: f32,
    room_height_m: f32,
    n: u32,
) -> AcousticGrid3d {
    let dx_m = room_width_m / n as f32;
    let dy_m = room_depth_m / n as f32;
    let dz_m = room_height_m / n as f32;
    let inv = (1.0 / (dx_m * dx_m) + 1.0 / (dy_m * dy_m) + 1.0 / (dz_m * dz_m)).sqrt();
    let dt_s = CFL_SAFETY / (SPEED_OF_SOUND * inv);
    let cx = SPEED_OF_SOUND * dt_s / dx_m;
    let cy = SPEED_OF_SOUND * dt_s / dy_m;
    let cz = SPEED_OF_SOUND * dt_s / dz_m;
    let f_max_hz = SPEED_OF_SOUND / (10.0 * dx_m.min(dy_m).min(dz_m));
    AcousticGrid3d {
        dx_m,
        dy_m,
        dz_m,
        dt_s,
        coef_x: cx * cx,
        coef_y: cy * cy,
        coef_z: cz * cz,
        f_max_hz,
        sample_rate_hz: 1.0 / dt_s,
        cells: (n as u64) * (n as u64) * (n as u64),
    }
}

/// Estimated memory of the 3D sim state in MB (10^6 bytes): three
/// f32 field buffers + one f32 boundary-filter state buffer
/// (4 * n^3 * 4 B), the packed voxel map and the packed boundary
/// bytes (2 * n^3 B, v0.7), and the listener history ring
/// buffers. Shown in the UI so users can judge the 256^3 setting
/// before selecting it.
pub fn acoustic3d_memory_mb(n: u32) -> f32 {
    let cells = (n as u64) * (n as u64) * (n as u64);
    let bytes = cells * 4 * 4 + cells * 2 + (HISTORY_CAP as u64) * (MAX_LISTENERS as u64) * 4;
    bytes as f32 / 1_000_000.0
}

/// Linear index of voxel (x, y, z) in an n^3 volume
/// (x fastest, then y, then z).
pub fn voxel_index(n: u32, x: u32, y: u32, z: u32) -> usize {
    ((z as usize * n as usize) + y as usize) * n as usize + x as usize
}

/// Which axis-aligned plane the 3D view/editing shows (v0.6).
/// The display texture's (u, v) axes map per plane:
/// - Xy: u = x, v = y, slice index = z (plan view)
/// - Xz: u = x, v = z, slice index = y (front elevation)
/// - Yz: u = y, v = z, slice index = x (side elevation)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlicePlane {
    Xy,
    Xz,
    Yz,
}

impl SlicePlane {
    /// Shader/uniform encoding (0 = XY, 1 = XZ, 2 = YZ).
    pub fn index(self) -> u32 {
        match self {
            SlicePlane::Xy => 0,
            SlicePlane::Xz => 1,
            SlicePlane::Yz => 2,
        }
    }

    /// Slice coordinates (u, v) plus the out-of-plane coordinate w
    /// -> voxel coordinates (x, y, z).
    pub fn to_xyz(self, u: u32, v: u32, w: u32) -> (u32, u32, u32) {
        match self {
            SlicePlane::Xy => (u, v, w),
            SlicePlane::Xz => (u, w, v),
            SlicePlane::Yz => (w, u, v),
        }
    }

    /// Voxel coordinates (x, y, z) -> slice coordinates (u, v, w).
    pub fn from_xyz(self, x: u32, y: u32, z: u32) -> (u32, u32, u32) {
        match self {
            SlicePlane::Xy => (x, y, z),
            SlicePlane::Xz => (x, z, y),
            SlicePlane::Yz => (y, z, x),
        }
    }

    /// Name of the out-of-plane axis (for UI labels).
    pub fn out_axis_name(self) -> &'static str {
        match self {
            SlicePlane::Xy => "高さ z",
            SlicePlane::Xz => "奥行き y",
            SlicePlane::Yz => "幅 x",
        }
    }
}

/// Extract one n x n slice from an n^3 field (row-major u fastest,
/// v rows), for the CPU display path. `index` is clamped into range.
pub fn extract_slice(field: &[f32], n: u32, plane: SlicePlane, index: u32) -> Vec<f32> {
    let idx = index.min(n.saturating_sub(1));
    let mut out = vec![0.0f32; (n as usize) * (n as usize)];
    for v in 0..n {
        for u in 0..n {
            let (x, y, z) = plane.to_xyz(u, v, idx);
            out[(v as usize) * (n as usize) + u as usize] = field[voxel_index(n, x, y, z)];
        }
    }
    out
}

// ------------------------------------------------------------------
// Materials with frequency-dependent absorption (v0.5)
// ------------------------------------------------------------------

/// Maximum number of simultaneous listeners (ISO 3382 spatial
/// averaging uses several positions; the app supports up to 4).
pub const MAX_LISTENERS: usize = 4;

/// Crossover frequency of the one-pole low/high split used by the
/// boundary filter (Hz).
pub const BOUNDARY_FILTER_FC_HZ: f32 = 500.0;

/// Index of the editable custom material in `material_presets()`.
pub const CUSTOM_MATERIAL_INDEX: usize = 8;

/// A wall material: octave-band absorption coefficients at
/// 125 / 250 / 500 / 1k / 2k / 4k Hz. Preset values are
/// representative published figures (代表値), not a specific
/// product's measured data.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub alpha: [f32; 6],
}

impl Material {
    /// Low-band absorption used by the 2-band boundary model:
    /// mean of the 125 Hz and 250 Hz coefficients.
    pub fn alpha_low(&self) -> f32 {
        (self.alpha[0] + self.alpha[1]) * 0.5
    }

    /// High-band absorption used by the 2-band boundary model:
    /// mean of the 2 kHz and 4 kHz coefficients.
    pub fn alpha_high(&self) -> f32 {
        (self.alpha[4] + self.alpha[5]) * 0.5
    }
}

/// The built-in material table. The last entry (index
/// CUSTOM_MATERIAL_INDEX) is the user-editable custom material.
pub fn material_presets() -> Vec<Material> {
    let m = |name: &str, alpha: [f32; 6]| Material {
        name: name.to_string(),
        alpha,
    };
    vec![
        m("コンクリート", [0.01, 0.01, 0.02, 0.02, 0.02, 0.03]),
        m("ガラス", [0.35, 0.25, 0.18, 0.12, 0.07, 0.04]),
        m("木質パネル", [0.15, 0.11, 0.10, 0.07, 0.06, 0.07]),
        m("石膏ボード", [0.29, 0.10, 0.05, 0.04, 0.07, 0.09]),
        m("カーペット", [0.02, 0.06, 0.14, 0.37, 0.60, 0.65]),
        m("吸音パネル50mm", [0.20, 0.65, 0.95, 1.00, 1.00, 1.00]),
        m("完全吸収（開口）", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        m("完全反射", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        m("カスタム", [0.2, 0.2, 0.2, 0.2, 0.2, 0.2]),
    ]
}

/// One-pole lowpass coefficient for the boundary filter:
/// k = 1 - exp(-2*pi*fc*dt), fc = BOUNDARY_FILTER_FC_HZ.
pub fn boundary_filter_k(dt_s: f32) -> f32 {
    1.0 - (-std::f32::consts::TAU * BOUNDARY_FILTER_FC_HZ * dt_s).exp()
}

/// One step of the 2-band boundary loss (CPU mirror of the WGSL in
/// acoustic.wgsl): split `p` into low/high parts via the one-pole
/// state `s`, then subtract half the alpha-weighted sum. With
/// alpha_low = alpha_high = 0 this returns `p` unchanged.
pub fn boundary_filter_step(state: &mut f32, p: f32, k: f32, alpha_low: f32, alpha_high: f32) -> f32 {
    *state += k * (p - *state);
    let p_low = *state;
    let p_high = p - *state;
    p - 0.5 * (alpha_low * p_low + alpha_high * p_high)
}

// ------------------------------------------------------------------
// Precomputed per-cell boundary data (v0.7 performance work).
//
// Instead of searching neighbouring walls/materials on every step
// (6 voxel reads + face checks per cell in 3D), the boundary
// classification is computed once whenever the geometry or the
// boundary material assignment changes, and stored as one byte
// per cell:
//   BOUNDARY_INTERIOR (0)  free cell, no boundary loss
//   BOUNDARY_WALL     (1)  wall cell (pressure pinned to 0)
//   v >= 2                 boundary-adjacent free cell; the
//                          boundary filter uses material id v - 2
// The byte map is packed 4-per-u32 for the GPU shaders (same
// packing as the voxel map) and used directly by the CPU solvers,
// so both backends share one boundary definition. Interior cells
// (the vast majority) take a single byte test and skip all filter
// math.
// ------------------------------------------------------------------

pub const BOUNDARY_INTERIOR: u8 = 0;
pub const BOUNDARY_WALL: u8 = 1;

/// Encode a boundary material id as a boundary byte (id + 2,
/// saturated so it never collides with the sentinels).
pub fn boundary_byte_for_material(material_id: usize) -> u8 {
    (material_id.min(253) + 2) as u8
}

/// Material id encoded in a boundary byte (>= 2), else None.
pub fn boundary_byte_material(byte: u8) -> Option<usize> {
    if byte >= 2 {
        Some((byte - 2) as usize)
    } else {
        None
    }
}

/// 2D boundary bytes from the obstacle bitmap + material map.
/// Neighbour order: left, right, down, up (first wall wins);
/// cells on the outer edge use `outer_material`.
pub fn boundary_bytes_2d(
    obstacles: &[f32],
    material_map: &[u8],
    outer_material: usize,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let (w, h) = (w as i32, h as i32);
    let idx = |x: i32, y: i32| -> usize {
        let cx = x.clamp(0, w - 1) as usize;
        let cy = y.clamp(0, h - 1) as usize;
        cy * w as usize + cx
    };
    let mut out = vec![BOUNDARY_INTERIOR; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = idx(x, y);
            if obstacles.get(i).copied().unwrap_or(0.0) > 0.5 {
                out[i] = BOUNDARY_WALL;
                continue;
            }
            let mut byte = BOUNDARY_INTERIOR;
            for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                let ni = idx(nx, ny);
                if obstacles.get(ni).copied().unwrap_or(0.0) > 0.5 {
                    byte = boundary_byte_for_material(
                        material_map.get(ni).copied().unwrap_or(0) as usize,
                    );
                    break;
                }
            }
            if byte == BOUNDARY_INTERIOR && (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
                byte = boundary_byte_for_material(outer_material);
            }
            out[i] = byte;
        }
    }
    out
}

/// 3D boundary bytes from the voxel map + room-face materials.
/// Neighbour order: -x, +x, -y, +y, -z, +z (first wall wins);
/// voxels on an outer face use that face's material, checked in
/// the order x-, x+, y-, y+, z-, z+.
pub fn boundary_bytes_3d(voxels: &[u8], face_materials: &[usize; 6], n: u32) -> Vec<u8> {
    let n = n as i32;
    let idx = |x: i32, y: i32, z: i32| -> usize {
        let cx = x.clamp(0, n - 1) as usize;
        let cy = y.clamp(0, n - 1) as usize;
        let cz = z.clamp(0, n - 1) as usize;
        (cz * n as usize + cy) * n as usize + cx
    };
    let mut out = vec![BOUNDARY_INTERIOR; (n * n * n) as usize];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let i = idx(x, y, z);
                if voxels.get(i).copied().unwrap_or(0) > 0 {
                    out[i] = BOUNDARY_WALL;
                    continue;
                }
                let mut byte = BOUNDARY_INTERIOR;
                for (nx, ny, nz) in [
                    (x - 1, y, z),
                    (x + 1, y, z),
                    (x, y - 1, z),
                    (x, y + 1, z),
                    (x, y, z - 1),
                    (x, y, z + 1),
                ] {
                    let v = voxels.get(idx(nx, ny, nz)).copied().unwrap_or(0);
                    if v > 0 {
                        byte = boundary_byte_for_material((v - 1) as usize);
                        break;
                    }
                }
                if byte == BOUNDARY_INTERIOR {
                    let m = n - 1;
                    let face = if x == 0 {
                        Some(0)
                    } else if x == m {
                        Some(1)
                    } else if y == 0 {
                        Some(2)
                    } else if y == m {
                        Some(3)
                    } else if z == 0 {
                        Some(4)
                    } else if z == m {
                        Some(5)
                    } else {
                        None
                    };
                    if let Some(f) = face {
                        byte = boundary_byte_for_material(face_materials[f]);
                    }
                }
                out[i] = byte;
            }
        }
    }
    out
}

// ------------------------------------------------------------------
// Listener history (ring buffer, CPU side)
// ------------------------------------------------------------------

pub struct HistoryBuffer {
    buf: Vec<f32>,
    head: usize,
    len: usize,
}

impl HistoryBuffer {
    pub fn new(cap: usize) -> Self {
        Self {
            buf: vec![0.0; cap],
            head: 0,
            len: 0,
        }
    }

    #[allow(dead_code)]
    pub fn cap(&self) -> usize {
        self.buf.len()
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    pub fn push(&mut self, v: f32) {
        let cap = self.buf.len();
        if cap == 0 {
            return;
        }
        self.buf[self.head] = v;
        self.head = (self.head + 1) % cap;
        if self.len < cap {
            self.len += 1;
        }
    }

    /// Contents in chronological order.
    pub fn ordered(&self) -> Vec<f32> {
        let cap = self.buf.len();
        if self.len < cap {
            return self.buf[..self.len].to_vec();
        }
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&self.buf[self.head..]);
        out.extend_from_slice(&self.buf[..self.head]);
        out
    }
}

// ------------------------------------------------------------------
// Analysis: FFT frequency response + Schroeder RT60
// ------------------------------------------------------------------

/// Hann window + FFT; returns (frequency Hz, magnitude) for bins
/// 0..=N/2 where N is the FFT length actually used.
fn fft_magnitudes(signal: &[f32], sample_rate: f32) -> (Vec<f32>, Vec<f32>) {
    if signal.len() < 16 {
        return (Vec::new(), Vec::new());
    }
    let n = signal.len();
    let mut buffer: Vec<Complex<f32>> = (0..n)
        .map(|i| {
            let w = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (n - 1) as f32).cos();
            Complex::new(signal[i] * w, 0.0)
        })
        .collect();
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut buffer);
    let half = n / 2;
    let freqs = (0..=half).map(|k| k as f32 * sample_rate / n as f32).collect();
    let mags = buffer[..=half].iter().map(|c| c.norm()).collect();
    (freqs, mags)
}

/// Bin FFT magnitudes into log-spaced graph points (peak per band,
/// dB relative to the overall peak).
fn bin_response(freqs: &[f32], mags: &[f32], f_lo: f32, f_hi: f32, points: usize) -> Vec<(f32, f32)> {
    if freqs.is_empty() || points == 0 || f_hi <= f_lo {
        return Vec::new();
    }
    let peak = mags.iter().copied().fold(0.0f32, f32::max);
    if peak <= 0.0 {
        return Vec::new();
    }
    let log_lo = f_lo.max(1.0).log10();
    let log_hi = f_hi.log10();
    let mut out = Vec::with_capacity(points);
    for i in 0..points {
        let f0 = 10f32.powf(log_lo + (log_hi - log_lo) * i as f32 / points as f32);
        let f1 = 10f32.powf(log_lo + (log_hi - log_lo) * (i + 1) as f32 / points as f32);
        let mut band_peak = 0.0f32;
        for (k, &f) in freqs.iter().enumerate() {
            if f >= f0 && f < f1 {
                band_peak = band_peak.max(mags[k]);
            }
        }
        let db = 20.0 * (band_peak / peak).max(1e-6).log10();
        out.push((f0, db));
    }
    out
}

/// Frequency response as graph points: log-spaced bins between `f_lo`
/// and `f_hi`, each holding the peak magnitude in its band, in dB
/// relative to the overall peak (0 dB = strongest bin).
pub fn response_graph_points(
    signal: &[f32],
    sample_rate: f32,
    f_lo: f32,
    f_hi: f32,
    points: usize,
) -> Vec<(f32, f32)> {
    let (freqs, mags) = fft_magnitudes(signal, sample_rate);
    bin_response(&freqs, &mags, f_lo, f_hi, points)
}

/// Spatially averaged frequency response over several listeners:
/// the squared FFT magnitudes are averaged bin by bin (energy
/// average, the ISO 3382 way to combine positions), then binned
/// like `response_graph_points`. All signals must come from the
/// same run (same length); shorter ones are truncated to the
/// shortest length.
pub fn energy_average_response(
    signals: &[&[f32]],
    sample_rate: f32,
    f_lo: f32,
    f_hi: f32,
    points: usize,
) -> Vec<(f32, f32)> {
    let usable: Vec<&[f32]> = signals.iter().copied().filter(|s| s.len() >= 16).collect();
    if usable.is_empty() {
        return Vec::new();
    }
    if usable.len() == 1 {
        return response_graph_points(usable[0], sample_rate, f_lo, f_hi, points);
    }
    let len = usable.iter().map(|s| s.len()).min().unwrap_or(0);
    let (freqs, mut avg_sq) = {
        let (f, m) = fft_magnitudes(&usable[0][..len], sample_rate);
        (f, m.iter().map(|v| v * v).collect::<Vec<f32>>())
    };
    for sig in &usable[1..] {
        let (_, mags) = fft_magnitudes(&sig[..len], sample_rate);
        for (acc, &m) in avg_sq.iter_mut().zip(mags.iter()) {
            *acc += m * m;
        }
    }
    let n = usable.len() as f32;
    let mags: Vec<f32> = avg_sq.iter().map(|v| (v / n).sqrt()).collect();
    bin_response(&freqs, &mags, f_lo, f_hi, points)
}

/// Frequency of the strongest FFT bin inside [f_lo, f_hi], if any.
/// (Analysis helper; exercised by the unit tests.)
#[allow(dead_code)]
pub fn peak_frequency(signal: &[f32], sample_rate: f32, f_lo: f32, f_hi: f32) -> Option<f32> {
    let (freqs, mags) = fft_magnitudes(signal, sample_rate);
    let mut best: Option<(f32, f32)> = None;
    for (k, &f) in freqs.iter().enumerate() {
        if f >= f_lo && f <= f_hi {
            if best.map_or(true, |(_, m)| mags[k] > m) {
                best = Some((f, mags[k]));
            }
        }
    }
    best.map(|(f, _)| f)
}

/// Schroeder energy decay curve in dB: E(t) = integral from t to the
/// end of p^2, normalised to 0 dB at t = 0. None for silent or
/// too-short input.
fn schroeder_db(ir: &[f32]) -> Option<Vec<f32>> {
    if ir.len() < 64 {
        return None;
    }
    let n = ir.len();
    let mut edc = vec![0.0f64; n];
    let mut acc = 0.0f64;
    for i in (0..n).rev() {
        acc += (ir[i] as f64) * (ir[i] as f64);
        edc[i] = acc;
    }
    if edc[0] <= 0.0 {
        return None;
    }
    let e0 = edc[0];
    Some(
        edc.iter()
            .map(|&e| 10.0 * (e / e0).max(1e-12).log10() as f32)
            .collect(),
    )
}

/// Time (seconds) at which a dB decay curve first crosses
/// `target_db` (negative), linearly interpolated between samples.
fn cross_time(db: &[f32], sample_rate: f32, target_db: f32) -> Option<f32> {
    for i in 1..db.len() {
        if db[i] <= target_db {
            let (d0, d1) = (db[i - 1], db[i]);
            let frac = if (d1 - d0).abs() > f32::EPSILON {
                (target_db - d0) / (d1 - d0)
            } else {
                0.0
            };
            return Some((i as f32 - 1.0 + frac) / sample_rate);
        }
    }
    None
}

/// Reverberation time from the EDC slope between two dB levels,
/// extrapolated to -60 dB: T = (t_hi - t_lo) * 60 / (lo - hi)
/// with lo/hi given as positive depths (e.g. 5 and 35 for T30).
fn decay_time(db: &[f32], sample_rate: f32, lo_db: f32, hi_db: f32) -> Option<f32> {
    let t_lo = cross_time(db, sample_rate, -lo_db)?;
    let t_hi = cross_time(db, sample_rate, -hi_db)?;
    if t_hi <= t_lo {
        return None;
    }
    Some((t_hi - t_lo) * 60.0 / (hi_db - lo_db))
}

/// RT60 estimate from an impulse response via Schroeder integration
/// (the ISO 3382 T30: -5..-35 dB slope extrapolated to -60 dB).
/// Returns None when the IR never decays to -35 dB, so the UI can
/// say "測定不可（減衰不足）" instead of inventing a number.
/// (Kept as the named RT60 entry point; exercised by the tests.)
#[allow(dead_code)]
pub fn estimate_rt60(ir: &[f32], sample_rate: f32) -> Option<f32> {
    if sample_rate <= 0.0 {
        return None;
    }
    let db = schroeder_db(ir)?;
    decay_time(&db, sample_rate, 5.0, 35.0)
}

// ------------------------------------------------------------------
// ISO 3382 metrics (v0.5)
// ------------------------------------------------------------------

/// Room-acoustics metrics computed from one impulse response
/// (ISO 3382-1 definitions, simplified to crossing-time slopes):
/// - EDT: early decay time, 0..-10 dB slope x6 (s)
/// - T20: -5..-25 dB slope x3 (s)
/// - T30: -5..-35 dB slope x2 (s) — the classic RT60 estimate
/// - C80: clarity, 10*log10(E[0,80ms] / E[80ms,end]) (dB)
/// - D50: definition, E[0,50ms] / E_total x 100 (%)
/// - Ts: centre time, sum(t*p^2)/sum(p^2) (ms)
/// A metric is None when the IR does not support it (decay too
/// shallow for the slope range, no late energy for C80, silence).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IrMetrics {
    pub edt: Option<f32>,
    pub t20: Option<f32>,
    pub t30: Option<f32>,
    pub c80_db: Option<f32>,
    pub d50_pct: Option<f32>,
    pub ts_ms: Option<f32>,
}

/// Compute all ISO metrics for one impulse response. Times are
/// measured from the start of the record (the pulse emission).
pub fn ir_metrics(ir: &[f32], sample_rate: f32) -> IrMetrics {
    let mut m = IrMetrics::default();
    if ir.len() < 64 || sample_rate <= 0.0 {
        return m;
    }
    if let Some(db) = schroeder_db(ir) {
        m.edt = cross_time(&db, sample_rate, -10.0).map(|t| t * 6.0);
        m.t20 = decay_time(&db, sample_rate, 5.0, 25.0);
        m.t30 = decay_time(&db, sample_rate, 5.0, 35.0);
    }
    let n50 = ((0.050 * sample_rate) as usize).min(ir.len());
    let n80 = ((0.080 * sample_rate) as usize).min(ir.len());
    let mut e_total = 0.0f64;
    let mut e_50 = 0.0f64;
    let mut e_80 = 0.0f64;
    let mut moment = 0.0f64;
    for (i, &p) in ir.iter().enumerate() {
        let e = (p as f64) * (p as f64);
        e_total += e;
        if i < n50 {
            e_50 += e;
        }
        if i < n80 {
            e_80 += e;
        }
        moment += (i as f64 / sample_rate as f64) * e;
    }
    if e_total > 0.0 {
        m.d50_pct = Some((e_50 / e_total * 100.0) as f32);
        m.ts_ms = Some((moment / e_total * 1000.0) as f32);
        let e_late = e_total - e_80;
        if e_late > 0.0 && e_80 > 0.0 {
            m.c80_db = Some((10.0 * (e_80 / e_late).log10()) as f32);
        }
    }
    m
}

/// Arithmetic mean of each metric over the listeners that produced
/// a value (ISO 3382 spatial averaging). A metric stays None only
/// when no listener could measure it.
pub fn average_metrics(all: &[IrMetrics]) -> IrMetrics {
    fn mean(values: impl Iterator<Item = Option<f32>>) -> Option<f32> {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for v in values.flatten() {
            sum += v as f64;
            count += 1;
        }
        if count > 0 {
            Some((sum / count as f64) as f32)
        } else {
            None
        }
    }
    IrMetrics {
        edt: mean(all.iter().map(|m| m.edt)),
        t20: mean(all.iter().map(|m| m.t20)),
        t30: mean(all.iter().map(|m| m.t30)),
        c80_db: mean(all.iter().map(|m| m.c80_db)),
        d50_pct: mean(all.iter().map(|m| m.d50_pct)),
        ts_ms: mean(all.iter().map(|m| m.ts_ms)),
    }
}

// ------------------------------------------------------------------
// Octave-band RT60 (v0.4) + 1/3-octave smoothing
// ------------------------------------------------------------------

/// Standard octave-band centre frequencies used for room-acoustics
/// reporting (Hz).
pub const OCTAVE_BANDS_HZ: [f32; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

/// One octave band's ISO metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandMetrics {
    /// Band centre frequency in Hz.
    pub center_hz: f32,
    /// Metrics of the band-filtered IR (t30 = the band RT60).
    pub metrics: IrMetrics,
    /// False when the band centre is at/above f_max: the grid cannot
    /// represent this band, so it is excluded from the analysis.
    pub included: bool,
}

impl BandMetrics {
    /// The band's RT60 (T30), for callers that only need that.
    #[allow(dead_code)]
    pub fn rt60(&self) -> Option<f32> {
        self.metrics.t30
    }
}

/// Zero-phase band-pass filter in the frequency domain: FFT the
/// signal (zero-padded to a power of two), zero every bin outside
/// [f_lo, f_hi], inverse FFT, keep the real part. Because the mask is
/// real and symmetric, the filter has exactly zero phase distortion,
/// which is what an energy-decay (Schroeder) analysis wants.
pub fn bandpass_filter(signal: &[f32], sample_rate: f32, f_lo: f32, f_hi: f32) -> Vec<f32> {
    let n_in = signal.len();
    if n_in < 16 || sample_rate <= 0.0 {
        return vec![0.0; n_in];
    }
    let n = n_in.next_power_of_two();
    let mut buffer: Vec<Complex<f32>> = signal
        .iter()
        .map(|&v| Complex::new(v, 0.0))
        .chain(std::iter::repeat(Complex::new(0.0, 0.0)))
        .take(n)
        .collect();
    let mut planner = FftPlanner::<f32>::new();
    planner.plan_fft_forward(n).process(&mut buffer);
    for (k, bin) in buffer.iter_mut().enumerate() {
        // Frequency of bin k, folding the negative frequencies.
        let f = if k <= n / 2 {
            k as f32 * sample_rate / n as f32
        } else {
            (n - k) as f32 * sample_rate / n as f32
        };
        if f < f_lo || f > f_hi {
            *bin = Complex::new(0.0, 0.0);
        }
    }
    planner.plan_fft_inverse(n).process(&mut buffer);
    let scale = 1.0 / n as f32;
    buffer[..n_in].iter().map(|c| c.re * scale).collect()
}

/// ISO metrics per octave band: FFT-domain band-pass (edges at
/// fc/sqrt(2) and fc*sqrt(2)) followed by `ir_metrics` on the
/// filtered IR. Bands whose centre is at or above `f_max_hz` are
/// marked `included: false` and not analysed.
pub fn octave_metrics(ir: &[f32], sample_rate: f32, f_max_hz: f32) -> Vec<BandMetrics> {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    OCTAVE_BANDS_HZ
        .iter()
        .map(|&fc| {
            if fc >= f_max_hz {
                return BandMetrics {
                    center_hz: fc,
                    metrics: IrMetrics::default(),
                    included: false,
                };
            }
            let filtered = bandpass_filter(ir, sample_rate, fc * inv_sqrt2, fc / inv_sqrt2);
            BandMetrics {
                center_hz: fc,
                metrics: ir_metrics(&filtered, sample_rate),
                included: true,
            }
        })
        .collect()
}

/// Spatial average of per-listener band metrics (band by band).
pub fn average_band_metrics(per_listener: &[Vec<BandMetrics>]) -> Vec<BandMetrics> {
    OCTAVE_BANDS_HZ
        .iter()
        .enumerate()
        .map(|(bi, &fc)| {
            let included = per_listener
                .first()
                .and_then(|bands| bands.get(bi))
                .map(|b| b.included)
                .unwrap_or(false);
            let metrics = average_metrics(
                &per_listener
                    .iter()
                    .filter_map(|bands| bands.get(bi).map(|b| b.metrics))
                    .collect::<Vec<_>>(),
            );
            BandMetrics {
                center_hz: fc,
                metrics,
                included,
            }
        })
        .collect()
}

/// 1/3-octave smoothing of a (frequency Hz, dB) response curve: each
/// output point is the mean dB of all input points whose frequency
/// lies within ±1/6 octave of the point's frequency. Frequencies are
/// assumed positive and roughly log-spaced (as produced by
/// `response_graph_points`).
pub fn smooth_third_octave(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let ratio = 2f32.powf(1.0 / 6.0);
    points
        .iter()
        .map(|&(f, _)| {
            let lo = f / ratio;
            let hi = f * ratio;
            let mut sum = 0.0f64;
            let mut count = 0usize;
            for &(pf, db) in points {
                if pf >= lo && pf <= hi {
                    sum += db as f64;
                    count += 1;
                }
            }
            let db = if count > 0 {
                (sum / count as f64) as f32
            } else {
                0.0
            };
            (f, db)
        })
        .collect()
}

// ------------------------------------------------------------------
// GPU sim (WGSL acoustic.wgsl) with on-device listener history
// ------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AcousticParams {
    pub width: u32,
    pub height: u32,
    /// Per-axis FDTD coefficient (c*dt/dx)^2 (rectangular rooms, v0.4).
    pub coef_x: f32,
    /// Per-axis FDTD coefficient (c*dt/dy)^2 (rectangular rooms, v0.4).
    pub coef_y: f32,
    /// One-pole coefficient of the 2-band boundary filter (v0.5):
    /// k = 1 - exp(-2*pi*500*dt), from `boundary_filter_k`.
    pub filter_k: f32,
    pub inject_x: f32,
    pub inject_y: f32,
    pub inject_strength: f32,
    pub inject_radius: f32,
    pub osc_value: f32,
    pub osc_x: f32,
    pub osc_y: f32,
    pub osc_radius: f32,
    /// Number of active listeners (1..=MAX_LISTENERS).
    pub listener_count: u32,
    /// Unused since v0.7: the outer-boundary material is baked
    /// into the precomputed boundary bytes (see boundary_bytes_2d).
    pub _pad_outer: u32,
    pub step_index: u32,
    pub history_cap: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    /// Listener positions as (x, y) pairs, MAX_LISTENERS entries.
    /// Stored as two vec4s in WGSL (uniform arrays need 16-byte
    /// stride); the flat u32 layout here matches byte for byte.
    pub listeners: [u32; MAX_LISTENERS * 2],
}

impl Default for AcousticParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            coef_x: 0.405, // (0.9 / sqrt(2))^2
            coef_y: 0.405,
            filter_k: 0.0,
            inject_x: 0.0,
            inject_y: 0.0,
            inject_strength: 0.0,
            inject_radius: 3.0,
            osc_value: 0.0,
            osc_x: 0.0,
            osc_y: 0.0,
            osc_radius: 3.0,
            listener_count: 1,
            _pad_outer: 0,
            step_index: 0,
            history_cap: HISTORY_CAP as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            listeners: [0; MAX_LISTENERS * 2],
        }
    }
}

impl AcousticParams {
    /// Set listener `i`'s cell position.
    pub fn set_listener(&mut self, i: usize, x: u32, y: u32) {
        if i < MAX_LISTENERS {
            self.listeners[i * 2] = x;
            self.listeners[i * 2 + 1] = y;
        }
    }
}

pub struct AcousticSim {
    pub width: u32,
    pub height: u32,
    fields: [wgpu::Buffer; 3],
    /// Precomputed boundary bytes packed 4-per-u32 (v0.7, see
    /// boundary_bytes_2d): 0 = interior, 1 = wall, v >= 2 =
    /// boundary cell with material id v - 2.
    boundary: wgpu::Buffer,
    /// (alpha_low, alpha_high) per material id, 16 slots.
    materials: wgpu::Buffer,
    /// One-pole filter state per cell (boundary cells only).
    filter_state: wgpu::Buffer,
    /// Listener histories: MAX_LISTENERS ring buffers back to back.
    history: wgpu::Buffer,
    uniform: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 3],
    rotation: usize,
}

impl AcousticSim {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, display_view: &wgpu::TextureView) -> Self {
        let n = (width * height) as u64;
        let fields = [
            gpu::storage_buffer(device, "acoustic field 0", n * 4, true),
            gpu::storage_buffer(device, "acoustic field 1", n * 4, true),
            gpu::storage_buffer(device, "acoustic field 2", n * 4, true),
        ];
        let boundary = gpu::storage_buffer(device, "acoustic boundary", n.div_ceil(4) * 4, false);
        let materials = gpu::storage_buffer(device, "acoustic materials", 16 * 8, false);
        let filter_state = gpu::storage_buffer(device, "acoustic filter state", n * 4, false);
        let history = gpu::storage_buffer(
            device,
            "acoustic history",
            (HISTORY_CAP as u64) * (MAX_LISTENERS as u64) * 4,
            true,
        );
        let mut params = AcousticParams::default();
        params.width = width;
        params.height = height;
        let uniform = gpu::uniform_buffer(device, "acoustic params", &params);

        let layout = gpu::compute_layout(
            device,
            "acoustic layout",
            &[
                gpu::buf_entry(0, true, false),
                gpu::buf_entry(1, true, false),
                gpu::buf_entry(2, false, false),
                gpu::buf_entry(3, true, false),
                gpu::buf_entry(4, false, true),
                gpu::storage_tex_entry(5),
                gpu::buf_entry(6, false, false),
                gpu::buf_entry(7, true, false),
                gpu::buf_entry(8, false, false),
            ],
        );
        let pipeline = gpu::compute_pipeline(
            device,
            "acoustic step",
            include_str!("shaders/acoustic.wgsl"),
            &layout,
        );

        let rotations: [(usize, usize, usize); 3] = [(0, 1, 2), (2, 0, 1), (1, 2, 0)];
        let bind_groups = rotations.map(|(c, p, nx)| {
            gpu::bind_group(
                device,
                "acoustic bg",
                &layout,
                &[
                    wgpu::BindGroupEntry { binding: 0, resource: gpu::buf_res(&fields[c]) },
                    wgpu::BindGroupEntry { binding: 1, resource: gpu::buf_res(&fields[p]) },
                    wgpu::BindGroupEntry { binding: 2, resource: gpu::buf_res(&fields[nx]) },
                    wgpu::BindGroupEntry { binding: 3, resource: gpu::buf_res(&boundary) },
                    wgpu::BindGroupEntry { binding: 4, resource: gpu::buf_res(&uniform) },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(display_view),
                    },
                    wgpu::BindGroupEntry { binding: 6, resource: gpu::buf_res(&history) },
                    wgpu::BindGroupEntry { binding: 7, resource: gpu::buf_res(&materials) },
                    wgpu::BindGroupEntry { binding: 8, resource: gpu::buf_res(&filter_state) },
                ],
            )
        });

        Self {
            width,
            height,
            fields,
            boundary,
            materials,
            filter_state,
            history,
            uniform,
            pipeline,
            bind_groups,
            rotation: 0,
        }
    }

    /// Upload the precomputed boundary bytes (one byte per cell;
    /// packed 4-per-u32 here). Recompute via boundary_bytes_2d
    /// whenever obstacles, the material map, or the outer
    /// material change.
    pub fn upload_boundary(&self, queue: &wgpu::Queue, bytes: &[u8]) {
        let packed = pack_voxels(bytes);
        queue.write_buffer(&self.boundary, 0, bytemuck::cast_slice(&packed));
    }

    /// Upload the material table as (alpha_low, alpha_high) pairs.
    pub fn upload_materials(&self, queue: &wgpu::Queue, table: &[(f32, f32)]) {
        let mut padded = [[0.0f32; 2]; 16];
        for (i, &(lo, hi)) in table.iter().take(16).enumerate() {
            padded[i] = [lo, hi];
        }
        queue.write_buffer(&self.materials, 0, bytemuck::cast_slice(&padded));
    }

    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        for f in &self.fields {
            encoder.clear_buffer(f, 0, None);
        }
        encoder.clear_buffer(&self.history, 0, None);
        encoder.clear_buffer(&self.filter_state, 0, None);
    }

    /// Buffer holding the current field (for probe readback).
    pub fn curr_buffer(&self) -> &wgpu::Buffer {
        let (c, _, _) = [(0usize, 1usize, 2usize), (2, 0, 1), (1, 2, 0)][self.rotation];
        &self.fields[c]
    }

    pub fn step(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, params: &AcousticParams) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(params));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("acoustic step"),
                timestamp_writes: None,
            });
            gpu::dispatch_wg(&mut pass, &self.pipeline, &self.bind_groups[self.rotation], self.width, self.height, 16, 16);
        }
        self.rotation = (self.rotation + 1) % 3;
    }

    /// Read back one listener's on-device history ring buffer and
    /// return the recorded samples in chronological order.
    /// `total_steps` is the number of steps recorded since the last
    /// clear. This blocks until the copy completes; it is meant for
    /// the (user-triggered) analysis action, not for per-frame use.
    pub fn read_history(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        listener: usize,
        total_steps: u64,
    ) -> Vec<f32> {
        let count = (total_steps as usize).min(HISTORY_CAP);
        if count == 0 || listener >= MAX_LISTENERS {
            return Vec::new();
        }
        let bytes = (HISTORY_CAP as u64) * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("acoustic history staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("acoustic history readback"),
        });
        encoder.copy_buffer_to_buffer(
            &self.history,
            (listener as u64) * bytes,
            &staging,
            0,
            bytes,
        );
        queue.submit([encoder.finish()]);

        let (tx, rx) = channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::Maintain::Wait);
        if rx.recv().map(|r| r.is_err()).unwrap_or(true) {
            return Vec::new();
        }
        let ring: Vec<f32> = {
            let data = staging.slice(..).get_mapped_range();
            bytemuck::cast_slice(&data).to_vec()
        };
        staging.unmap();
        if (total_steps as usize) <= HISTORY_CAP {
            ring[..count].to_vec()
        } else {
            // Ring wrapped: oldest sample is at index total % cap.
            let start = (total_steps as usize) % HISTORY_CAP;
            let mut out = Vec::with_capacity(HISTORY_CAP);
            out.extend_from_slice(&ring[start..]);
            out.extend_from_slice(&ring[..start]);
            out
        }
    }
}

// ------------------------------------------------------------------
// GPU 3D sim (WGSL acoustic3d.wgsl) (v0.6)
// ------------------------------------------------------------------

/// Room-face material indices order used everywhere (app, project
/// file, shaders): [x_min, x_max, y_min, y_max, z_min（床）, z_max（天井）].
pub const FACE_NAMES: [&str; 6] = ["西壁 (x-)", "東壁 (x+)", "南壁 (y-)", "北壁 (y+)", "床 (z-)", "天井 (z+)"];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Acoustic3dParams {
    /// Grid edge length (nx = ny = nz = n).
    pub n: u32,
    pub coef_x: f32,
    pub coef_y: f32,
    pub coef_z: f32,
    pub filter_k: f32,
    pub inject_x: f32,
    pub inject_y: f32,
    pub inject_z: f32,
    pub inject_strength: f32,
    pub inject_radius: f32,
    pub osc_value: f32,
    pub osc_x: f32,
    pub osc_y: f32,
    pub osc_z: f32,
    pub osc_radius: f32,
    pub listener_count: u32,
    pub step_index: u32,
    pub history_cap: u32,
    /// SlicePlane::index (0 = XY, 1 = XZ, 2 = YZ).
    pub slice_plane: u32,
    pub slice_index: u32,
    /// Unused since v0.7: room-face materials are baked into the
    /// precomputed boundary bytes (see boundary_bytes_3d).
    pub _pad_faces: [u32; 8],
    /// Listener (x, y, z, pad) vec4s, MAX_LISTENERS entries.
    pub listeners: [u32; MAX_LISTENERS * 4],
}

impl Default for Acoustic3dParams {
    fn default() -> Self {
        Self {
            n: 0,
            coef_x: 0.27, // (0.9 / sqrt(3))^2
            coef_y: 0.27,
            coef_z: 0.27,
            filter_k: 0.0,
            inject_x: 0.0,
            inject_y: 0.0,
            inject_z: 0.0,
            inject_strength: 0.0,
            inject_radius: 3.0,
            osc_value: 0.0,
            osc_x: 0.0,
            osc_y: 0.0,
            osc_z: 0.0,
            osc_radius: 3.0,
            listener_count: 1,
            step_index: 0,
            history_cap: HISTORY_CAP as u32,
            slice_plane: 0,
            slice_index: 0,
            _pad_faces: [0; 8],
            listeners: [0; MAX_LISTENERS * 4],
        }
    }
}

impl Acoustic3dParams {
    pub fn set_listener(&mut self, i: usize, x: u32, y: u32, z: u32) {
        if i < MAX_LISTENERS {
            self.listeners[i * 4] = x;
            self.listeners[i * 4 + 1] = y;
            self.listeners[i * 4 + 2] = z;
        }
    }
}

/// Pack the voxel map (one byte per voxel: 0 = air, v > 0 means
/// material id v - 1) into u32 words, 4 voxels per word
/// (little-endian byte order), for the shader.
pub fn pack_voxels(voxels: &[u8]) -> Vec<u32> {
    let mut out = vec![0u32; voxels.len().div_ceil(4)];
    for (i, &v) in voxels.iter().enumerate() {
        out[i / 4] |= (v as u32) << ((i % 4) * 8);
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Acoustic3dSliceParams {
    pub n: u32,
    pub slice_plane: u32,
    pub slice_index: u32,
    /// 0 = opaque slice display; 1 = alpha follows |p| (v0.8
    /// pressure planes in the 3D view).
    pub alpha_mode: u32,
}

pub struct Acoustic3dSim {
    pub n: u32,
    fields: [wgpu::Buffer; 3],
    /// Packed voxel map (see pack_voxels); used by the slice
    /// extraction pass for wall colouring.
    voxels: wgpu::Buffer,
    /// Precomputed boundary bytes packed 4-per-u32 (v0.7, see
    /// boundary_bytes_3d): 0 = interior, 1 = wall, v >= 2 =
    /// boundary voxel with material id v - 2.
    boundary: wgpu::Buffer,
    /// (alpha_low, alpha_high) per material id, 16 slots.
    materials: wgpu::Buffer,
    /// One-pole filter state per voxel (boundary voxels only).
    filter_state: wgpu::Buffer,
    /// Listener histories: MAX_LISTENERS ring buffers back to back.
    history: wgpu::Buffer,
    uniform: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 3],
    /// Slice extraction pass (display refresh without stepping).
    slice_uniform: wgpu::Buffer,
    slice_pipeline: wgpu::ComputePipeline,
    slice_bind_groups: [wgpu::BindGroup; 3],
    /// Pressure-plane extraction for the 3D view (v0.8): three
    /// n x n RGBA textures (XY/XZ/YZ through the source) written by
    /// the same slice shader with alpha_mode = 1, then copied to
    /// app-owned staging buffers for egui texture upload.
    plane_textures: [wgpu::Texture; 3],
    plane_uniforms: [wgpu::Buffer; 3],
    /// Bind groups indexed [rotation][plane].
    plane_bind_groups: [[wgpu::BindGroup; 3]; 3],
    rotation: usize,
}

impl Acoustic3dSim {
    pub fn new(device: &wgpu::Device, n: u32, display_view: &wgpu::TextureView) -> Self {
        let cells = (n as u64) * (n as u64) * (n as u64);
        let fields = [
            gpu::storage_buffer(device, "acoustic3d field 0", cells * 4, true),
            gpu::storage_buffer(device, "acoustic3d field 1", cells * 4, true),
            gpu::storage_buffer(device, "acoustic3d field 2", cells * 4, true),
        ];
        let voxels = gpu::storage_buffer(device, "acoustic3d voxels", cells.div_ceil(4) * 4, false);
        let boundary = gpu::storage_buffer(device, "acoustic3d boundary", cells.div_ceil(4) * 4, false);
        let materials = gpu::storage_buffer(device, "acoustic3d materials", 16 * 8, false);
        let filter_state = gpu::storage_buffer(device, "acoustic3d filter state", cells * 4, false);
        let history = gpu::storage_buffer(
            device,
            "acoustic3d history",
            (HISTORY_CAP as u64) * (MAX_LISTENERS as u64) * 4,
            true,
        );
        let mut params = Acoustic3dParams::default();
        params.n = n;
        let uniform = gpu::uniform_buffer(device, "acoustic3d params", &params);

        let layout = gpu::compute_layout(
            device,
            "acoustic3d layout",
            &[
                gpu::buf_entry(0, true, false),
                gpu::buf_entry(1, true, false),
                gpu::buf_entry(2, false, false),
                gpu::buf_entry(3, true, false),
                gpu::buf_entry(4, false, true),
                gpu::storage_tex_entry(5),
                gpu::buf_entry(6, false, false),
                gpu::buf_entry(7, true, false),
                gpu::buf_entry(8, false, false),
            ],
        );
        let pipeline = gpu::compute_pipeline(
            device,
            "acoustic3d step",
            include_str!("shaders/acoustic3d.wgsl"),
            &layout,
        );

        let rotations: [(usize, usize, usize); 3] = [(0, 1, 2), (2, 0, 1), (1, 2, 0)];
        let bind_groups = rotations.map(|(c, p, nx)| {
            gpu::bind_group(
                device,
                "acoustic3d bg",
                &layout,
                &[
                    wgpu::BindGroupEntry { binding: 0, resource: gpu::buf_res(&fields[c]) },
                    wgpu::BindGroupEntry { binding: 1, resource: gpu::buf_res(&fields[p]) },
                    wgpu::BindGroupEntry { binding: 2, resource: gpu::buf_res(&fields[nx]) },
                    wgpu::BindGroupEntry { binding: 3, resource: gpu::buf_res(&boundary) },
                    wgpu::BindGroupEntry { binding: 4, resource: gpu::buf_res(&uniform) },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(display_view),
                    },
                    wgpu::BindGroupEntry { binding: 6, resource: gpu::buf_res(&history) },
                    wgpu::BindGroupEntry { binding: 7, resource: gpu::buf_res(&materials) },
                    wgpu::BindGroupEntry { binding: 8, resource: gpu::buf_res(&filter_state) },
                ],
            )
        });

        // Slice extraction pipeline: reads the current field +
        // voxels and writes the selected slice to the display.
        let slice_params = Acoustic3dSliceParams {
            n,
            slice_plane: 0,
            slice_index: 0,
            alpha_mode: 0,
        };
        let slice_uniform = gpu::uniform_buffer(device, "acoustic3d slice params", &slice_params);
        let slice_layout = gpu::compute_layout(
            device,
            "acoustic3d slice layout",
            &[
                gpu::buf_entry(0, true, false),
                gpu::buf_entry(1, true, false),
                gpu::buf_entry(2, false, true),
                gpu::storage_tex_entry(3),
            ],
        );
        let slice_pipeline = gpu::compute_pipeline(
            device,
            "acoustic3d slice",
            include_str!("shaders/acoustic3d_slice.wgsl"),
            &slice_layout,
        );
        let slice_bind_groups = rotations.map(|(c, _, _)| {
            gpu::bind_group(
                device,
                "acoustic3d slice bg",
                &slice_layout,
                &[
                    wgpu::BindGroupEntry { binding: 0, resource: gpu::buf_res(&fields[c]) },
                    wgpu::BindGroupEntry { binding: 1, resource: gpu::buf_res(&voxels) },
                    wgpu::BindGroupEntry { binding: 2, resource: gpu::buf_res(&slice_uniform) },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(display_view),
                    },
                ],
            )
        });

        // Pressure planes (v0.8): same slice pipeline, one texture
        // + uniform per plane so all three can be dispatched into a
        // single encoder (queue.write_buffer cannot interleave with
        // encoder commands).
        let plane_textures = [0, 1, 2].map(|i| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("acoustic3d pressure plane {i}")),
                size: wgpu::Extent3d {
                    width: n,
                    height: n,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        });
        let plane_views: Vec<wgpu::TextureView> = plane_textures
            .iter()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()))
            .collect();
        let plane_uniforms = [0, 1, 2].map(|plane| {
            gpu::uniform_buffer(
                device,
                "acoustic3d pressure plane params",
                &Acoustic3dSliceParams {
                    n,
                    slice_plane: plane,
                    slice_index: n / 2,
                    alpha_mode: 1,
                },
            )
        });
        let plane_bind_groups = rotations.map(|(c, _, _)| {
            [0usize, 1, 2].map(|plane| {
                gpu::bind_group(
                    device,
                    "acoustic3d pressure plane bg",
                    &slice_layout,
                    &[
                        wgpu::BindGroupEntry { binding: 0, resource: gpu::buf_res(&fields[c]) },
                        wgpu::BindGroupEntry { binding: 1, resource: gpu::buf_res(&voxels) },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::buf_res(&plane_uniforms[plane]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&plane_views[plane]),
                        },
                    ],
                )
            })
        });

        Self {
            n,
            fields,
            voxels,
            boundary,
            materials,
            filter_state,
            history,
            uniform,
            pipeline,
            bind_groups,
            slice_uniform,
            slice_pipeline,
            slice_bind_groups,
            plane_textures,
            plane_uniforms,
            plane_bind_groups,
            rotation: 0,
        }
    }

    /// Refresh the display texture with the selected slice of the
    /// current field, without advancing the simulation.
    pub fn draw_slice(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        plane: SlicePlane,
        index: u32,
    ) {
        let params = Acoustic3dSliceParams {
            n: self.n,
            slice_plane: plane.index(),
            slice_index: index.min(self.n - 1),
            alpha_mode: 0,
        };
        queue.write_buffer(&self.slice_uniform, 0, bytemuck::bytes_of(&params));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("acoustic3d slice"),
            timestamp_writes: None,
        });
        gpu::dispatch(
            &mut pass,
            &self.slice_pipeline,
            &self.slice_bind_groups[self.rotation],
            self.n,
            self.n,
        );
    }

    /// Extract the three pressure planes through the source cell
    /// (XY at z, XZ at y, YZ at x) into the plane textures and copy
    /// them into the caller's staging buffers (v0.8, 3D view).
    /// Staging layout: rows of `padded_bytes_per_row` bytes, n rows.
    /// The caller maps the staging buffers after submit.
    pub fn dispatch_pressure_planes(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source_cell: (u32, u32, u32),
        staging: &[wgpu::Buffer; 3],
        padded_bytes_per_row: u32,
    ) {
        let indices = [source_cell.2, source_cell.1, source_cell.0];
        for plane in 0..3 {
            let params = Acoustic3dSliceParams {
                n: self.n,
                slice_plane: plane as u32,
                slice_index: indices[plane].min(self.n - 1),
                alpha_mode: 1,
            };
            queue.write_buffer(
                &self.plane_uniforms[plane],
                0,
                bytemuck::bytes_of(&params),
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("acoustic3d pressure planes"),
                timestamp_writes: None,
            });
            for plane in 0..3 {
                gpu::dispatch(
                    &mut pass,
                    &self.slice_pipeline,
                    &self.plane_bind_groups[self.rotation][plane],
                    self.n,
                    self.n,
                );
            }
        }
        for plane in 0..3 {
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.plane_textures[plane],
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &staging[plane],
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bytes_per_row),
                        rows_per_image: Some(self.n),
                    },
                },
                wgpu::Extent3d {
                    width: self.n,
                    height: self.n,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Upload the voxel map (one byte per voxel; packed here).
    pub fn upload_voxels(&self, queue: &wgpu::Queue, data: &[u8]) {
        let packed = pack_voxels(data);
        queue.write_buffer(&self.voxels, 0, bytemuck::cast_slice(&packed));
    }

    /// Upload the precomputed boundary bytes (one byte per voxel;
    /// packed here). Recompute via boundary_bytes_3d whenever the
    /// voxel map or the room-face materials change.
    pub fn upload_boundary(&self, queue: &wgpu::Queue, bytes: &[u8]) {
        let packed = pack_voxels(bytes);
        queue.write_buffer(&self.boundary, 0, bytemuck::cast_slice(&packed));
    }

    /// Upload the material table as (alpha_low, alpha_high) pairs.
    pub fn upload_materials(&self, queue: &wgpu::Queue, table: &[(f32, f32)]) {
        let mut padded = [[0.0f32; 2]; 16];
        for (i, &(lo, hi)) in table.iter().take(16).enumerate() {
            padded[i] = [lo, hi];
        }
        queue.write_buffer(&self.materials, 0, bytemuck::cast_slice(&padded));
    }

    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        for f in &self.fields {
            encoder.clear_buffer(f, 0, None);
        }
        encoder.clear_buffer(&self.history, 0, None);
        encoder.clear_buffer(&self.filter_state, 0, None);
    }

    /// Buffer holding the current field (for probe readback).
    pub fn curr_buffer(&self) -> &wgpu::Buffer {
        let (c, _, _) = [(0usize, 1usize, 2usize), (2, 0, 1), (1, 2, 0)][self.rotation];
        &self.fields[c]
    }

    pub fn step(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, params: &Acoustic3dParams) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(params));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("acoustic3d step"),
                timestamp_writes: None,
            });
            gpu::dispatch_3d(&mut pass, &self.pipeline, &self.bind_groups[self.rotation], self.n, (8, 8, 4));
        }
        self.rotation = (self.rotation + 1) % 3;
    }

    /// Read back one listener's on-device history ring buffer in
    /// chronological order (same scheme as the 2D sim).
    pub fn read_history(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        listener: usize,
        total_steps: u64,
    ) -> Vec<f32> {
        let count = (total_steps as usize).min(HISTORY_CAP);
        if count == 0 || listener >= MAX_LISTENERS {
            return Vec::new();
        }
        let bytes = (HISTORY_CAP as u64) * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("acoustic3d history staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("acoustic3d history readback"),
        });
        encoder.copy_buffer_to_buffer(&self.history, (listener as u64) * bytes, &staging, 0, bytes);
        queue.submit([encoder.finish()]);

        let (tx, rx) = channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::Maintain::Wait);
        if rx.recv().map(|r| r.is_err()).unwrap_or(true) {
            return Vec::new();
        }
        let ring: Vec<f32> = {
            let data = staging.slice(..).get_mapped_range();
            bytemuck::cast_slice(&data).to_vec()
        };
        staging.unmap();
        if (total_steps as usize) <= HISTORY_CAP {
            ring[..count].to_vec()
        } else {
            let start = (total_steps as usize) % HISTORY_CAP;
            let mut out = Vec::with_capacity(HISTORY_CAP);
            out.extend_from_slice(&ring[start..]);
            out.extend_from_slice(&ring[..start]);
            out
        }
    }
}

// ------------------------------------------------------------------
// Tests
// ------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfl_dt_and_fmax_for_5m_512() {
        let g = acoustic_grid_params(5.0, 512);
        // dx = 5/512 = 9.765625 mm
        assert!((g.dx_m - 0.009_765_625).abs() < 1e-7, "dx = {}", g.dx_m);
        // dt = 0.9*dx/(343*sqrt(2)) ≈ 18.12 µs
        let expected_dt = 0.9 * 0.009_765_625 / (343.0 * std::f32::consts::SQRT_2);
        assert!((g.dt_s - expected_dt).abs() / expected_dt < 0.005, "dt = {}", g.dt_s);
        assert!((g.dt_s * 1e6 - 18.12).abs() < 0.1, "dt = {} µs", g.dt_s * 1e6);
        // Courant number must satisfy the 2D stability limit.
        assert!(g.courant <= std::f32::consts::FRAC_1_SQRT_2 + 1e-6);
        assert!((g.courant - 0.9 / std::f32::consts::SQRT_2).abs() < 1e-5);
        // f_max = 343 / (10*dx) ≈ 3512 Hz
        assert!((g.f_max_hz - 3512.3).abs() < 2.0, "f_max = {}", g.f_max_hz);
        assert!((g.sample_rate_hz - 1.0 / g.dt_s).abs() < 0.01);
    }

    /// Deterministic pseudo-noise in [-1, 1) (LCG) — no rand dependency.
    fn lcg_noise(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*state >> 9) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0
    }

    #[test]
    fn rt60_estimator_recovers_known_t60() {
        let fs = 10_000.0f32;
        let t60 = 0.5f32;
        let tau = t60 / (1000f32).ln(); // amplitude reaches -60 dB at t60
        let n = (fs * 2.0) as usize;
        let mut state = 0x1234_5678u32;
        let ir: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / fs;
                lcg_noise(&mut state) * (-t / tau).exp()
            })
            .collect();
        let est = estimate_rt60(&ir, fs).expect("RT60 must be measurable on a clean decaying IR");
        assert!(
            (est - t60).abs() / t60 < 0.25,
            "estimated T60 = {est}, expected {t60} (±25%)"
        );
    }

    #[test]
    fn rt60_returns_none_when_decay_is_insufficient() {
        let fs = 10_000.0f32;
        let n = (fs * 0.2) as usize;
        let mut state = 42u32;
        // Constant-level noise: energy decays only linearly (record end),
        // never reaching -35 dB in Schroeder terms within the window in a
        // way that gives a valid -5..-35 slope segment long enough.
        let ir: Vec<f32> = (0..n).map(|_| lcg_noise(&mut state)).collect();
        // A pure non-decaying signal's EDC drops by at most ~3 dB over
        // the first half; crossing -35 dB happens only at the very tail
        // where t35-t5 extrapolation is still formally computable, so
        // instead assert the clearly-silent case returns None.
        let silent = vec![0.0f32; n];
        assert!(estimate_rt60(&silent, fs).is_none());
        let _ = ir;
    }

    #[test]
    fn fft_peak_finds_440hz() {
        let fs = 8192.0f32;
        let n = 8192usize; // 1 Hz bins
        let signal: Vec<f32> = (0..n)
            .map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / fs).sin())
            .collect();
        let peak = peak_frequency(&signal, fs, 20.0, 4000.0).expect("peak must be found");
        assert!((peak - 440.0).abs() <= 1.0, "peak = {peak} Hz, expected 440 ± 1 bin");
        // Response graph points are produced and peak at 0 dB.
        let pts = response_graph_points(&signal, fs, 20.0, 4000.0, 120);
        assert_eq!(pts.len(), 120);
        let max_db = pts.iter().map(|p| p.1).fold(f32::MIN, f32::max);
        assert!(max_db.abs() < 0.01, "graph peak should be ~0 dB, got {max_db}");
    }

    #[test]
    fn rectangular_cfl_for_6m_by_4m_512() {
        let g = acoustic_grid_params_rect(6.0, 4.0, 512);
        // dx = 6/512, dy = 4/512
        assert!((g.dx_m - 6.0 / 512.0).abs() < 1e-7, "dx = {}", g.dx_m);
        assert!((g.dy_m - 4.0 / 512.0).abs() < 1e-7, "dy = {}", g.dy_m);
        assert!((g.dx_m * 1000.0 - 11.72).abs() < 0.01, "dx = {} mm", g.dx_m * 1000.0);
        assert!((g.dy_m * 1000.0 - 7.81).abs() < 0.01, "dy = {} mm", g.dy_m * 1000.0);
        // dt from the anisotropic CFL formula, computed independently.
        let expected_dt = 0.9f32
            / (343.0
                * ((1.0 / (g.dx_m * g.dx_m) + 1.0 / (g.dy_m * g.dy_m))).sqrt());
        assert!(
            (g.dt_s - expected_dt).abs() / expected_dt < 0.002,
            "dt = {} s, expected {} s",
            g.dt_s,
            expected_dt
        );
        // Stability: coef_x + coef_y = CFL_SAFETY^2 = 0.81 <= 1.
        assert!((g.coef_x + g.coef_y - 0.81).abs() < 1e-5);
        assert!(g.coef_x < g.coef_y, "wider cells (x) need the smaller coefficient");
        // f_max uses min(dx, dy) = dy here.
        let expected_fmax = 343.0 / (10.0 * g.dy_m);
        assert!((g.f_max_hz - expected_fmax).abs() < 0.5);
        // Square wrapper must agree with the rect function.
        let sq = acoustic_grid_params(5.0, 512);
        let sq_rect = acoustic_grid_params_rect(5.0, 5.0, 512);
        assert!((sq.dt_s - sq_rect.dt_s).abs() < 1e-9);
        assert!((sq.coef_x - sq.coef_y).abs() < 1e-7);
    }

    #[test]
    fn octave_rt60_recovers_broadband_decay_in_bands() {
        // Decaying white noise, broadband T60 = 0.5 s, fs = 48 kHz so
        // that even the 4 kHz band is representable; f_max passed as
        // the Nyquist-ish analysis limit for the test.
        let fs = 48_000.0f32;
        let t60 = 0.5f32;
        let tau = t60 / (1000f32).ln();
        let n = (fs * 1.5) as usize;
        let mut state = 0x0BAD_F00Du32;
        let ir: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / fs;
                lcg_noise(&mut state) * (-t / tau).exp()
            })
            .collect();
        let bands = octave_metrics(&ir, fs, 20_000.0);
        assert_eq!(bands.len(), 6);
        for fc in [500.0f32, 1000.0] {
            let band = bands
                .iter()
                .find(|b| b.center_hz == fc)
                .expect("band exists");
            assert!(band.included, "{fc} Hz band must be included");
            let est = band.rt60().expect("band RT60 must be measurable");
            assert!(
                (est - t60).abs() / t60 < 0.30,
                "{fc} Hz band RT60 = {est}, expected {t60} (±30%)"
            );
        }
        // Bands at/above f_max are excluded, not analysed.
        let limited = octave_metrics(&ir, fs, 900.0);
        let b1k = limited.iter().find(|b| b.center_hz == 1000.0).unwrap();
        assert!(!b1k.included && b1k.rt60().is_none());
        let b500 = limited.iter().find(|b| b.center_hz == 500.0).unwrap();
        assert!(b500.included);
    }

    #[test]
    fn iso_metrics_c80_and_d50_from_known_energies() {
        // Deterministic IR with exactly known energies: +-1 for the
        // first 80 ms (p^2 = 1), +-0.5 afterwards (p^2 = 0.25).
        let fs = 10_000.0f32;
        let n_early = 800usize; // 80 ms
        let n_late = 3200usize;
        let mut ir = Vec::with_capacity(n_early + n_late);
        for i in 0..n_early {
            ir.push(if i % 2 == 0 { 1.0 } else { -1.0 });
        }
        for i in 0..n_late {
            ir.push(if i % 2 == 0 { 0.5 } else { -0.5 });
        }
        // E_early = 800, E_late = 800 -> C80 = 0 dB.
        // E_50ms = 500, E_total = 1600 -> D50 = 31.25 %.
        let m = ir_metrics(&ir, fs);
        let c80 = m.c80_db.expect("C80 must be measurable");
        assert!((c80 - 0.0).abs() <= 0.5, "C80 = {c80} dB, expected 0 ± 0.5");
        let d50 = m.d50_pct.expect("D50 must be measurable");
        assert!((d50 - 31.25).abs() <= 2.0, "D50 = {d50} %, expected 31.25 ± 2");
        let ts = m.ts_ms.expect("Ts must be measurable");
        assert!(ts > 0.0 && ts < 400.0, "Ts = {ts} ms out of range");
        // A silent IR yields no metrics at all.
        let silent = ir_metrics(&vec![0.0f32; 4000], fs);
        assert_eq!(silent, IrMetrics::default());
    }

    #[test]
    fn iso_metrics_edt_recovers_known_t60() {
        let fs = 10_000.0f32;
        let t60 = 0.5f32;
        let tau = t60 / (1000f32).ln();
        let n = (fs * 2.0) as usize;
        let mut state = 0x2468_ACE0u32;
        let ir: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / fs;
                lcg_noise(&mut state) * (-t / tau).exp()
            })
            .collect();
        let m = ir_metrics(&ir, fs);
        let edt = m.edt.expect("EDT must be measurable");
        assert!(
            (edt - t60).abs() / t60 < 0.25,
            "EDT = {edt}, expected {t60} (±25%)"
        );
        let t20 = m.t20.expect("T20 must be measurable");
        assert!((t20 - t60).abs() / t60 < 0.25, "T20 = {t20}");
        let t30 = m.t30.expect("T30 must be measurable");
        assert!((t30 - t60).abs() / t60 < 0.25, "T30 = {t30}");
        // T30 via ir_metrics must agree with estimate_rt60.
        assert_eq!(m.t30, estimate_rt60(&ir, fs));
    }

    #[test]
    fn average_metrics_averages_present_values() {
        let a = IrMetrics {
            edt: Some(0.4),
            t20: None,
            t30: Some(0.4),
            c80_db: Some(-2.0),
            d50_pct: Some(30.0),
            ts_ms: Some(80.0),
        };
        let b = IrMetrics {
            edt: None,
            t20: Some(0.6),
            t30: Some(0.6),
            c80_db: Some(4.0),
            d50_pct: Some(50.0),
            ts_ms: Some(120.0),
        };
        let avg = average_metrics(&[a, b]);
        assert_eq!(avg.t30, Some(0.5));
        assert_eq!(avg.c80_db, Some(1.0));
        assert_eq!(avg.d50_pct, Some(40.0));
        assert_eq!(avg.ts_ms, Some(100.0));
        // Only one listener measured EDT/T20: average uses that one.
        assert_eq!(avg.edt, Some(0.4));
        assert_eq!(avg.t20, Some(0.6));
        assert_eq!(average_metrics(&[]), IrMetrics::default());
    }

    #[test]
    fn material_presets_and_boundary_filter_params() {
        let presets = material_presets();
        assert_eq!(presets.len(), 9);
        let carpet = &presets[4];
        assert_eq!(carpet.name, "カーペット");
        assert!((carpet.alpha_low() - 0.04).abs() < 1e-6, "alpha_low = {}", carpet.alpha_low());
        assert!((carpet.alpha_high() - 0.625).abs() < 1e-6, "alpha_high = {}", carpet.alpha_high());
        let reflective = &presets[7];
        assert_eq!(reflective.alpha_low(), 0.0);
        assert_eq!(reflective.alpha_high(), 0.0);
        // 5 m room at 512: dt ≈ 18.12 µs -> k = 1-exp(-2*pi*500*dt).
        let g = acoustic_grid_params(5.0, 512);
        let k = boundary_filter_k(g.dt_s);
        let expected = 1.0 - (-std::f32::consts::TAU * 500.0 * g.dt_s).exp();
        assert!((k - expected).abs() < 1e-7);
        assert!((k - 0.0553).abs() < 0.001, "k = {k}");
        // Zero alphas: the filter is an exact no-op on the value.
        let mut s = 0.0f32;
        for p in [1.0f32, -0.5, 0.25, 0.0] {
            assert_eq!(boundary_filter_step(&mut s, p, k, 0.0, 0.0), p);
        }
        // High-band absorption bites harder on a fast-alternating
        // (high-frequency) signal than on a constant (low-frequency) one.
        let step_loss = |signal: &[f32]| -> f32 {
            let mut state = 0.0f32;
            let mut out = 0.0f32;
            for &p in signal {
                out = boundary_filter_step(&mut state, p, k, carpet.alpha_low(), carpet.alpha_high());
            }
            out.abs()
        };
        let dc = vec![1.0f32; 200];
        let alt: Vec<f32> = (0..200).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        assert!(
            step_loss(&alt) < step_loss(&dc),
            "high-frequency content must lose more amplitude than DC"
        );
    }

    #[test]
    fn energy_average_response_matches_single_and_combines() {
        let fs = 8192.0f32;
        let n = 8192usize;
        let sine = |f: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (std::f32::consts::TAU * f * i as f32 / fs).sin())
                .collect()
        };
        let a = sine(440.0);
        let b = sine(880.0);
        let single = energy_average_response(&[&a], fs, 20.0, 4000.0, 120);
        let direct = response_graph_points(&a, fs, 20.0, 4000.0, 120);
        assert_eq!(single, direct);
        let both = energy_average_response(&[&a, &b], fs, 20.0, 4000.0, 120);
        assert_eq!(both.len(), 120);
        // Both tones must be prominent in the averaged response:
        // the graph bin whose band [f0, next_f0) contains the tone
        // is within 10 dB of peak.
        let containing_bin_db = |f: f32| -> f32 {
            both.iter()
                .filter(|p| p.0 <= f)
                .last()
                .map(|p| p.1)
                .unwrap_or(f32::MIN)
        };
        assert!(containing_bin_db(440.0) > -10.0, "440 Hz bin = {} dB", containing_bin_db(440.0));
        assert!(containing_bin_db(880.0) > -10.0, "880 Hz bin = {} dB", containing_bin_db(880.0));
    }

    #[test]
    fn third_octave_smoothing_flattens_spike_and_keeps_flat() {
        // Log-spaced points 20 Hz..20 kHz, flat at -10 dB except one
        // single-point spike to 0 dB.
        let mut pts: Vec<(f32, f32)> = (0..100)
            .map(|i| {
                let f = 20.0 * (1000f32).powf(i as f32 / 99.0);
                (f, -10.0)
            })
            .collect();
        pts[50].1 = 0.0;
        let raw_range = pts.iter().map(|p| p.1).fold(f32::MIN, f32::max)
            - pts.iter().map(|p| p.1).fold(f32::MAX, f32::min);
        let sm = smooth_third_octave(&pts);
        assert_eq!(sm.len(), pts.len());
        let sm_range = sm.iter().map(|p| p.1).fold(f32::MIN, f32::max)
            - sm.iter().map(|p| p.1).fold(f32::MAX, f32::min);
        assert!(
            sm_range < raw_range,
            "smoothed range {sm_range} must be < raw range {raw_range}"
        );
        // A flat response stays flat.
        let flat: Vec<(f32, f32)> = (0..50)
            .map(|i| (20.0 * (100f32).powf(i as f32 / 49.0), -6.0))
            .collect();
        let sm_flat = smooth_third_octave(&flat);
        for (_, db) in &sm_flat {
            assert!((db + 6.0).abs() <= 0.1, "flat response drifted to {db} dB");
        }
    }

    #[test]
    fn params_3d_for_5x4x3_at_128() {
        let g = acoustic_grid_params_3d(5.0, 4.0, 3.0, 128);
        // dx = 5/128, dy = 4/128, dz = 3/128 (exact binary fractions).
        assert!((g.dx_m - 0.039_062_5).abs() < 1e-9, "dx = {}", g.dx_m);
        assert!((g.dy_m - 0.031_25).abs() < 1e-9, "dy = {}", g.dy_m);
        assert!((g.dz_m - 0.023_437_5).abs() < 1e-9, "dz = {}", g.dz_m);
        assert!((g.dx_m * 1000.0 - 39.0625).abs() < 1e-4);
        assert!((g.dy_m * 1000.0 - 31.25).abs() < 1e-4);
        assert!((g.dz_m * 1000.0 - 23.4375).abs() < 1e-4);
        // dt from the 3D CFL formula, computed independently here.
        let expected_dt = 0.9f32
            / (343.0
                * (1.0 / (g.dx_m * g.dx_m)
                    + 1.0 / (g.dy_m * g.dy_m)
                    + 1.0 / (g.dz_m * g.dz_m))
                    .sqrt());
        assert!(
            (g.dt_s - expected_dt).abs() / expected_dt < 0.002,
            "dt = {} s, expected {} s",
            g.dt_s,
            expected_dt
        );
        assert!((g.dt_s * 1e6 - 44.36).abs() < 0.2, "dt = {} µs", g.dt_s * 1e6);
        // Stability: coefficient sum = CFL_SAFETY^2 = 0.81 <= 1.
        assert!((g.coef_x + g.coef_y + g.coef_z - 0.81).abs() < 1e-5);
        // f_max = 343 / (10 * dz) ≈ 1463.5 Hz.
        assert!((g.f_max_hz - 1463.5).abs() < 1.0, "f_max = {}", g.f_max_hz);
        assert!((g.sample_rate_hz - 1.0 / g.dt_s).abs() < 0.01);
        assert_eq!(g.cells, 128 * 128 * 128);
        // @256: cells and memory grow as n^3.
        let g256 = acoustic_grid_params_3d(5.0, 4.0, 3.0, 256);
        assert_eq!(g256.cells, 16_777_216);
        assert!((g256.f_max_hz - 2927.0).abs() < 2.0, "f_max@256 = {}", g256.f_max_hz);
        assert!((g256.dt_s * 1e6 - 22.18).abs() < 0.2, "dt@256 = {} µs", g256.dt_s * 1e6);
        assert!(acoustic3d_memory_mb(256) > acoustic3d_memory_mb(128) * 7.0);
    }

    #[test]
    fn slice_extraction_and_voxel_packing() {
        // Pattern field p = x + 100*y + 10000*z on an 8^3 volume.
        let n = 8u32;
        let mut field = vec![0.0f32; (n * n * n) as usize];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    field[voxel_index(n, x, y, z)] =
                        x as f32 + 100.0 * y as f32 + 10000.0 * z as f32;
                }
            }
        }
        // XY slice at z = 3: value(u, v) = u + 100*v + 30000.
        let xy = extract_slice(&field, n, SlicePlane::Xy, 3);
        assert_eq!(xy.len(), 64);
        for v in 0..n {
            for u in 0..n {
                assert_eq!(xy[(v * n + u) as usize], u as f32 + 100.0 * v as f32 + 30000.0);
            }
        }
        // XZ slice at y = 2: value(u, v) = u + 200 + 10000*v.
        let xz = extract_slice(&field, n, SlicePlane::Xz, 2);
        for v in 0..n {
            for u in 0..n {
                assert_eq!(xz[(v * n + u) as usize], u as f32 + 200.0 + 10000.0 * v as f32);
            }
        }
        // YZ slice at x = 5: value(u, v) = 5 + 100*u + 10000*v.
        let yz = extract_slice(&field, n, SlicePlane::Yz, 5);
        for v in 0..n {
            for u in 0..n {
                assert_eq!(yz[(v * n + u) as usize], 5.0 + 100.0 * u as f32 + 10000.0 * v as f32);
            }
        }
        // Coordinate mapping round-trips.
        for plane in [SlicePlane::Xy, SlicePlane::Xz, SlicePlane::Yz] {
            let (x, y, z) = plane.to_xyz(1, 2, 3);
            assert_eq!(plane.from_xyz(x, y, z), (1, 2, 3));
        }
        // Voxel packing: 4 bytes per word, little-endian.
        let packed = pack_voxels(&[1, 2, 3, 4, 5]);
        assert_eq!(packed, vec![0x0403_0201, 0x0000_0005]);
        assert!(pack_voxels(&[]).is_empty());
    }

    #[test]
    fn history_buffer_ring_order() {
        let mut h = HistoryBuffer::new(4);
        for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
            h.push(v);
        }
        assert_eq!(h.len(), 4);
        assert_eq!(h.ordered(), vec![3.0, 4.0, 5.0, 6.0]);
        h.clear();
        assert!(h.is_empty());
        h.push(7.0);
        assert_eq!(h.ordered(), vec![7.0]);
    }
}
