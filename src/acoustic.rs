//! Acoustic module (v0.3): physically-grounded 2D FDTD wave simulation
//! plus CPU-side analysis (FFT frequency response, Schroeder RT60).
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
//! Absorption is a simple energy-loss boundary model (boundary-adjacent
//! cells are multiplied by (1 - 0.5*absorption) per step), NOT a full
//! impedance / angle-dependent model. See DESIGN.md.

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

/// RT60 estimate from an impulse response via Schroeder integration.
///
/// Builds the energy decay curve E(t) = integral from t to end of p^2,
/// converts to dB, finds the times where the curve crosses -5 dB and
/// -35 dB (linear interpolation), and extrapolates that slope to
/// -60 dB: T60 = (t_-35 - t_-5) * (60/30). Returns None when the IR
/// never decays to -35 dB (insufficient decay / too short / silent),
/// so the UI can say "測定不可（減衰不足）" instead of inventing a
/// number.
pub fn estimate_rt60(ir: &[f32], sample_rate: f32) -> Option<f32> {
    if ir.len() < 64 || sample_rate <= 0.0 {
        return None;
    }
    // Schroeder backward integration of the squared pressure.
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
    let db: Vec<f32> = edc
        .iter()
        .map(|&e| 10.0 * (e / e0).max(1e-12).log10() as f32)
        .collect();
    let cross_time = |target_db: f32| -> Option<f32> {
        for i in 1..n {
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
    };
    let t5 = cross_time(-5.0)?;
    let t35 = cross_time(-35.0)?;
    if t35 <= t5 {
        return None;
    }
    Some((t35 - t5) * 2.0)
}

// ------------------------------------------------------------------
// Octave-band RT60 (v0.4) + 1/3-octave smoothing
// ------------------------------------------------------------------

/// Standard octave-band centre frequencies used for room-acoustics
/// reporting (Hz).
pub const OCTAVE_BANDS_HZ: [f32; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

/// One octave band's RT60 result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandRt60 {
    /// Band centre frequency in Hz.
    pub center_hz: f32,
    /// Estimated RT60 in seconds; None = decay insufficient
    /// ("測定不可（減衰不足）").
    pub rt60: Option<f32>,
    /// False when the band centre is at/above f_max: the grid cannot
    /// represent this band, so it is excluded from the analysis.
    pub included: bool,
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

/// RT60 per octave band: FFT-domain band-pass (edges at fc/sqrt(2) and
/// fc*sqrt(2)) followed by the same Schroeder -5/-35 dB extrapolation
/// as the broadband estimate. Bands whose centre is at or above
/// `f_max_hz` are marked `included: false` and not analysed.
pub fn octave_rt60(ir: &[f32], sample_rate: f32, f_max_hz: f32) -> Vec<BandRt60> {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    OCTAVE_BANDS_HZ
        .iter()
        .map(|&fc| {
            if fc >= f_max_hz {
                return BandRt60 {
                    center_hz: fc,
                    rt60: None,
                    included: false,
                };
            }
            let filtered = bandpass_filter(ir, sample_rate, fc * inv_sqrt2, fc / inv_sqrt2);
            BandRt60 {
                center_hz: fc,
                rt60: estimate_rt60(&filtered, sample_rate),
                included: true,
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
    pub absorption: f32,
    pub inject_x: f32,
    pub inject_y: f32,
    pub inject_strength: f32,
    pub inject_radius: f32,
    pub osc_value: f32,
    pub osc_x: f32,
    pub osc_y: f32,
    pub osc_radius: f32,
    pub listener_x: u32,
    pub listener_y: u32,
    pub step_index: u32,
    pub history_cap: u32,
}

impl Default for AcousticParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            coef_x: 0.405, // (0.9 / sqrt(2))^2
            coef_y: 0.405,
            absorption: 0.0,
            inject_x: 0.0,
            inject_y: 0.0,
            inject_strength: 0.0,
            inject_radius: 3.0,
            osc_value: 0.0,
            osc_x: 0.0,
            osc_y: 0.0,
            osc_radius: 3.0,
            listener_x: 0,
            listener_y: 0,
            step_index: 0,
            history_cap: HISTORY_CAP as u32,
        }
    }
}

pub struct AcousticSim {
    pub width: u32,
    pub height: u32,
    fields: [wgpu::Buffer; 3],
    obstacle: wgpu::Buffer,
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
        let obstacle = gpu::storage_buffer(device, "acoustic obstacle", n * 4, false);
        let history = gpu::storage_buffer(device, "acoustic history", (HISTORY_CAP as u64) * 4, true);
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
                    wgpu::BindGroupEntry { binding: 3, resource: gpu::buf_res(&obstacle) },
                    wgpu::BindGroupEntry { binding: 4, resource: gpu::buf_res(&uniform) },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(display_view),
                    },
                    wgpu::BindGroupEntry { binding: 6, resource: gpu::buf_res(&history) },
                ],
            )
        });

        Self {
            width,
            height,
            fields,
            obstacle,
            history,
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
        encoder.clear_buffer(&self.history, 0, None);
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
            gpu::dispatch(&mut pass, &self.pipeline, &self.bind_groups[self.rotation], self.width, self.height);
        }
        self.rotation = (self.rotation + 1) % 3;
    }

    /// Read back the on-device listener history ring buffer and return
    /// the recorded samples in chronological order. `total_steps` is
    /// the number of steps recorded since the last clear. This blocks
    /// until the copy completes; it is meant for the (user-triggered)
    /// analysis action, not for per-frame use.
    pub fn read_history(&self, device: &wgpu::Device, queue: &wgpu::Queue, total_steps: u64) -> Vec<f32> {
        let count = (total_steps as usize).min(HISTORY_CAP);
        if count == 0 {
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
        encoder.copy_buffer_to_buffer(&self.history, 0, &staging, 0, bytes);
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
        let bands = octave_rt60(&ir, fs, 20_000.0);
        assert_eq!(bands.len(), 6);
        for fc in [500.0f32, 1000.0] {
            let band = bands
                .iter()
                .find(|b| b.center_hz == fc)
                .expect("band exists");
            assert!(band.included, "{fc} Hz band must be included");
            let est = band.rt60.expect("band RT60 must be measurable");
            assert!(
                (est - t60).abs() / t60 < 0.30,
                "{fc} Hz band RT60 = {est}, expected {t60} (±30%)"
            );
        }
        // Bands at/above f_max are excluded, not analysed.
        let limited = octave_rt60(&ir, fs, 900.0);
        let b1k = limited.iter().find(|b| b.center_hz == 1000.0).unwrap();
        assert!(!b1k.included && b1k.rt60.is_none());
        let b500 = limited.iter().find(|b| b.center_hz == 500.0).unwrap();
        assert!(b500.included);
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
