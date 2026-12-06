//! Analysis export (v0.4): frequency-response CSV, listener-waveform
//! WAV / CSV, and display PNG. All formats are written from plain
//! functions here so they can be unit-tested headlessly; the app only
//! adds the file dialogs (rfd) and the data gathering.

use std::path::Path;

use crate::acoustic::{BandMetrics, IrMetrics};

/// Physical context written into every export's header so a file stays
/// interpretable outside the app (reports, spreadsheets).
#[derive(Clone, Debug)]
pub struct AnalysisMeta {
    pub room_width_m: f32,
    pub room_height_m: f32,
    pub grid: u32,
    pub dx_m: f32,
    pub dy_m: f32,
    pub dt_s: f32,
    pub f_max_hz: f32,
    /// Material used at the outer boundary (name + band alphas).
    pub outer_material: String,
    /// Summary of wall materials in use (name + cell count).
    pub materials_summary: String,
    /// Source position in grid-cell coordinates.
    pub source_cell: (f32, f32),
    /// Listener positions in grid cells.
    pub listener_cells: Vec<(u32, u32)>,
    /// True when the analysis came from the 3D acoustic mode (v0.6);
    /// the fields below are only written to the header then.
    pub dimension_3d: bool,
    /// Room depth in metres (3D only).
    pub room_depth_m: f32,
    /// Cell size along z in metres (3D only).
    pub dz_m: f32,
    /// Room-face materials summary (3D only).
    pub face_materials: String,
    /// Source position in voxel coordinates (3D only).
    pub source_cell3d: (f32, f32, f32),
    /// Listener positions in voxel coordinates (3D only).
    pub listener_cells3d: Vec<(u32, u32, u32)>,
}

/// One listener's analysis results for the CSV export (also used
/// for the spatial average, with label "average").
#[derive(Clone, Debug)]
pub struct ListenerExport {
    pub label: String,
    pub broadband: IrMetrics,
    pub bands: Vec<BandMetrics>,
}

fn meta_header(meta: &AnalysisMeta) -> String {
    if meta.dimension_3d {
        let listeners: Vec<String> = meta
            .listener_cells3d
            .iter()
            .map(|(x, y, z)| format!("({x}, {y}, {z})"))
            .collect();
        return format!(
            "# Hybrid Sim Studio v{} acoustic analysis export (3D)\n\
             # room: {:.2} m (W) x {:.2} m (D) x {:.2} m (H), grid: {}^3\n\
             # dx: {:.3} mm, dy: {:.3} mm, dz: {:.3} mm, dt: {:.3} us, sample_rate: {:.1} Hz\n\
             # f_max: {:.1} Hz (10 points per wavelength)\n\
             # face_materials: {}\n\
             # wall_materials: {}\n\
             # source_cell: ({:.1}, {:.1}, {:.1}), listener_cells: {}\n",
            env!("CARGO_PKG_VERSION"),
            meta.room_width_m,
            meta.room_depth_m,
            meta.room_height_m,
            meta.grid,
            meta.dx_m * 1000.0,
            meta.dy_m * 1000.0,
            meta.dz_m * 1000.0,
            meta.dt_s * 1e6,
            1.0 / meta.dt_s,
            meta.f_max_hz,
            meta.face_materials,
            meta.materials_summary,
            meta.source_cell3d.0,
            meta.source_cell3d.1,
            meta.source_cell3d.2,
            listeners.join(", "),
        );
    }
    let listeners: Vec<String> = meta
        .listener_cells
        .iter()
        .map(|(x, y)| format!("({x}, {y})"))
        .collect();
    format!(
        "# Hybrid Sim Studio v{} acoustic analysis export\n\
         # room: {:.2} m x {:.2} m, grid: {} x {}\n\
         # dx: {:.3} mm, dy: {:.3} mm, dt: {:.3} us, sample_rate: {:.1} Hz\n\
         # f_max: {:.1} Hz (10 points per wavelength)\n\
         # outer_material: {}\n\
         # wall_materials: {}\n\
         # source_cell: ({:.1}, {:.1}), listener_cells: {}\n",
        env!("CARGO_PKG_VERSION"),
        meta.room_width_m,
        meta.room_height_m,
        meta.grid,
        meta.grid,
        meta.dx_m * 1000.0,
        meta.dy_m * 1000.0,
        meta.dt_s * 1e6,
        1.0 / meta.dt_s,
        meta.f_max_hz,
        meta.outer_material,
        meta.materials_summary,
        meta.source_cell.0,
        meta.source_cell.1,
        listeners.join(", "),
    )
}

fn fmt_metric(v: Option<f32>, decimals: usize) -> String {
    match v {
        Some(x) => format!("{x:.decimals$}"),
        None => "not_measurable".to_string(),
    }
}

/// Frequency-response CSV: header comments (physical context, the
/// ISO metrics table with one column per listener plus the spatial
/// average, and a per-listener section), then `freq_hz,db` rows
/// for the energy-averaged response, with a `reference_db` column
/// when a stored A/B reference curve is given. Reference values
/// are matched to the nearest frequency point.
pub fn response_csv(
    meta: &AnalysisMeta,
    points: &[(f32, f32)],
    reference: Option<&[(f32, f32)]>,
    listeners: &[ListenerExport],
    average: &ListenerExport,
) -> String {
    let mut out = meta_header(meta);
    // --- ISO metrics table (rows = metrics, columns = listeners + average)
    let mut columns: Vec<&ListenerExport> = listeners.iter().collect();
    columns.push(average);
    let header: Vec<&str> = columns.iter().map(|c| c.label.as_str()).collect();
    out.push_str(&format!("# iso_metrics_broadband: metric, {}\n", header.join(", ")));
    let broadband_rows: [(&str, fn(&IrMetrics) -> Option<f32>, usize); 6] = [
        ("EDT_s", |m| m.edt, 3),
        ("T20_s", |m| m.t20, 3),
        ("T30_RT60_s", |m| m.t30, 3),
        ("C80_dB", |m| m.c80_db, 2),
        ("D50_pct", |m| m.d50_pct, 1),
        ("Ts_ms", |m| m.ts_ms, 1),
    ];
    for (name, get, decimals) in broadband_rows {
        let values: Vec<String> = columns
            .iter()
            .map(|c| fmt_metric(get(&c.broadband), decimals))
            .collect();
        out.push_str(&format!("#   {name}: {}\n", values.join(", ")));
    }
    // --- Per-band T30 / C80 tables
    for (title, get, decimals) in [
        ("band_T30_s", (|b: &BandMetrics| b.metrics.t30) as fn(&BandMetrics) -> Option<f32>, 3usize),
        ("band_C80_dB", (|b: &BandMetrics| b.metrics.c80_db) as fn(&BandMetrics) -> Option<f32>, 2usize),
    ] {
        out.push_str(&format!("# {title}: band_Hz, {}\n", header.join(", ")));
        for (bi, band) in average.bands.iter().enumerate() {
            if !band.included {
                out.push_str(&format!("#   {:.0}: excluded (>= f_max)\n", band.center_hz));
                continue;
            }
            let values: Vec<String> = columns
                .iter()
                .map(|c| {
                    c.bands
                        .get(bi)
                        .map(|b| fmt_metric(get(b), decimals))
                        .unwrap_or_else(|| "not_measurable".to_string())
                })
                .collect();
            out.push_str(&format!("#   {:.0}: {}\n", band.center_hz, values.join(", ")));
        }
    }
    // --- Per-listener sections (full metric detail)
    for (i, l) in listeners.iter().enumerate() {
        let cell = if meta.dimension_3d {
            meta.listener_cells3d
                .get(i)
                .map(|(x, y, z)| format!("({x}, {y}, {z})"))
                .unwrap_or_else(|| "(?, ?, ?)".to_string())
        } else {
            meta.listener_cells
                .get(i)
                .map(|(x, y)| format!("({x}, {y})"))
                .unwrap_or_else(|| "(?, ?)".to_string())
        };
        out.push_str(&format!("# listener {} {} cell {}:\n", i + 1, l.label, cell));
        let m = &l.broadband;
        out.push_str(&format!(
            "#   EDT_s: {}, T20_s: {}, T30_RT60_s: {}, C80_dB: {}, D50_pct: {}, Ts_ms: {}\n",
            fmt_metric(m.edt, 3),
            fmt_metric(m.t20, 3),
            fmt_metric(m.t30, 3),
            fmt_metric(m.c80_db, 2),
            fmt_metric(m.d50_pct, 1),
            fmt_metric(m.ts_ms, 1),
        ));
        for b in &l.bands {
            if b.included {
                out.push_str(&format!(
                    "#   {:.0} Hz: T30_s: {}, C80_dB: {}, D50_pct: {}\n",
                    b.center_hz,
                    fmt_metric(b.metrics.t30, 3),
                    fmt_metric(b.metrics.c80_db, 2),
                    fmt_metric(b.metrics.d50_pct, 1),
                ));
            } else {
                out.push_str(&format!("#   {:.0} Hz: excluded (>= f_max)\n", b.center_hz));
            }
        }
    }
    if reference.is_some() {
        out.push_str("freq_hz,db,reference_db\n");
    } else {
        out.push_str("freq_hz,db\n");
    }
    for &(f, db) in points {
        match reference {
            Some(r) => {
                let ref_db = nearest_db(r, f).unwrap_or(f32::NAN);
                out.push_str(&format!("{f:.2},{db:.3},{ref_db:.3}\n"));
            }
            None => out.push_str(&format!("{f:.2},{db:.3}\n")),
        }
    }
    out
}

fn nearest_db(points: &[(f32, f32)], f: f32) -> Option<f32> {
    points
        .iter()
        .min_by(|a, b| {
            (a.0.ln() - f.ln())
                .abs()
                .partial_cmp(&(b.0.ln() - f.ln()).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|p| p.1)
}

/// Listener waveform CSV: `time_s,pressure` rows.
/// (Single-listener convenience wrapper around the multi version.)
#[allow(dead_code)]
pub fn waveform_csv(signal: &[f32], dt_s: f32) -> String {
    waveform_csv_multi(&[signal], dt_s)
}

/// Multi-listener waveform CSV: `time_s,listener1,listener2,...`
/// rows. Signals are padded with 0.0 to the longest length.
pub fn waveform_csv_multi(signals: &[&[f32]], dt_s: f32) -> String {
    let n = signals.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = String::with_capacity(n * 24);
    out.push_str("time_s");
    for i in 0..signals.len() {
        out.push_str(&format!(",listener{}", i + 1));
    }
    out.push('\n');
    for i in 0..n {
        out.push_str(&format!("{:.6}", i as f32 * dt_s));
        for s in signals {
            out.push_str(&format!(",{:.6}", s.get(i).copied().unwrap_or(0.0)));
        }
        out.push('\n');
    }
    out
}

/// Write the listener waveform as a 16-bit mono WAV. The sample rate
/// is 1/dt rounded to the nearest integer (the FDTD step rate). f32
/// samples are clamped to [-1, 1] and scaled to i16.
/// (Single-listener convenience wrapper around the multi version.)
#[allow(dead_code)]
pub fn write_wav(path: &Path, signal: &[f32], sample_rate_hz: f32) -> Result<(), String> {
    write_wav_multi(path, &[signal], sample_rate_hz)
}

/// Write several listener waveforms as one interleaved 16-bit WAV
/// (one channel per listener, same sample rate).
pub fn write_wav_multi(path: &Path, signals: &[&[f32]], sample_rate_hz: f32) -> Result<(), String> {
    if signals.is_empty() {
        return Err("書き出す波形がありません".to_string());
    }
    let spec = hound::WavSpec {
        channels: signals.len() as u16,
        sample_rate: sample_rate_hz.round().max(1.0) as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| format!("WAVを開けません: {e}"))?;
    let n = signals.iter().map(|s| s.len()).max().unwrap_or(0);
    for i in 0..n {
        for s in signals {
            let v = s.get(i).copied().unwrap_or(0.0);
            let sample = (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer
                .write_sample(sample)
                .map_err(|e| format!("WAV書き込みに失敗: {e}"))?;
        }
    }
    writer
        .finalize()
        .map_err(|e| format!("WAVの完了に失敗: {e}"))?;
    Ok(())
}

/// Write an RGBA8 buffer (row-major, no padding) as a PNG file.
pub fn write_png(path: &Path, rgba: &[u8], width: u32, height: u32) -> Result<(), String> {
    if rgba.len() != (width * height * 4) as usize {
        return Err(format!(
            "PNG用バッファのサイズが不正です ({} bytes, {}x{})",
            rgba.len(),
            width,
            height
        ));
    }
    let file = std::fs::File::create(path).map_err(|e| format!("PNGファイルを作成できません: {e}"))?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| format!("PNGヘッダ書き込みに失敗: {e}"))?;
    png_writer
        .write_image_data(rgba)
        .map_err(|e| format!("PNG書き込みに失敗: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_write_read_back() {
        let signal: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        let fs = 55_188.0f32; // ~1/18.12us, exercises the rounding
        let path = std::env::temp_dir().join("hss_test_waveform.wav");
        write_wav(&path, &signal, fs).expect("write wav");
        let mut reader = hound::WavReader::open(&path).expect("read wav");
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(spec.sample_rate, fs.round() as u32);
        let samples: Vec<i16> = reader
            .samples::<i16>()
            .collect::<Result<_, _>>()
            .expect("samples");
        assert_eq!(samples.len(), signal.len());
        // Peak sample should be close to 0.5 * i16::MAX.
        let peak = samples.iter().map(|s| s.abs()).max().unwrap();
        assert!((peak as i32 - (0.5 * i16::MAX as f32) as i32).abs() < 200);
        let _ = std::fs::remove_file(&path);

        // Multi-channel: one channel per listener, interleaved.
        let sig_b: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.02).cos() * 0.25).collect();
        let path2 = std::env::temp_dir().join("hss_test_waveform_multi.wav");
        write_wav_multi(&path2, &[&signal, &sig_b], fs).expect("write multi wav");
        let mut reader2 = hound::WavReader::open(&path2).expect("read multi wav");
        assert_eq!(reader2.spec().channels, 2);
        let samples2: Vec<i16> = reader2
            .samples::<i16>()
            .collect::<Result<_, _>>()
            .expect("multi samples");
        assert_eq!(samples2.len(), 2000);
        let _ = std::fs::remove_file(&path2);
    }

    #[test]
    fn csv_formats_include_header_and_rows() {
        let meta = AnalysisMeta {
            room_width_m: 6.0,
            room_height_m: 4.0,
            grid: 512,
            dx_m: 6.0 / 512.0,
            dy_m: 4.0 / 512.0,
            dt_s: 1.7e-5,
            f_max_hz: 4390.0,
            outer_material: "コンクリート".to_string(),
            materials_summary: "カーペット: 120 cells".to_string(),
            source_cell: (64.0, 128.0),
            listener_cells: vec![(400, 256), (100, 100)],
            dimension_3d: false,
            room_depth_m: 0.0,
            dz_m: 0.0,
            face_materials: String::new(),
            source_cell3d: (0.0, 0.0, 0.0),
            listener_cells3d: Vec::new(),
        };
        let bands: Vec<BandMetrics> = crate::acoustic::OCTAVE_BANDS_HZ
            .iter()
            .map(|&fc| BandMetrics {
                center_hz: fc,
                metrics: IrMetrics {
                    t30: Some(0.85),
                    c80_db: Some(2.0),
                    ..IrMetrics::default()
                },
                included: fc < 4390.0,
            })
            .collect();
        let mk = |label: &str, t30: f32| ListenerExport {
            label: label.to_string(),
            broadband: IrMetrics {
                edt: Some(0.8),
                t20: Some(0.84),
                t30: Some(t30),
                c80_db: Some(1.5),
                d50_pct: Some(42.0),
                ts_ms: Some(95.0),
            },
            bands: bands.clone(),
        };
        let listeners = vec![mk("L1", 0.85), mk("L2", 0.75)];
        let average = mk("average", 0.80);
        let pts = vec![(100.0, -3.0), (1000.0, 0.0)];
        let csv = response_csv(&meta, &pts, None, &listeners, &average);
        assert!(csv.contains("# room: 6.00 m x 4.00 m"));
        assert!(csv.contains("# outer_material: コンクリート"));
        assert!(csv.contains("# iso_metrics_broadband: metric, L1, L2, average"));
        assert!(csv.contains("#   T30_RT60_s: 0.850, 0.750, 0.800"));
        assert!(csv.contains("# band_T30_s: band_Hz, L1, L2, average"));
        assert!(csv.contains("# listener 1 L1 cell (400, 256):"));
        assert!(csv.contains("# listener 2 L2 cell (100, 100):"));
        assert!(csv.contains("freq_hz,db\n"));
        assert!(csv.contains("1000.00,0.000"));
        let csv_ref = response_csv(&meta, &pts, Some(&pts), &listeners, &average);
        assert!(csv_ref.contains("freq_hz,db,reference_db"));

        // 3D meta writes the 3D header lines instead.
        let mut meta3d = meta.clone();
        meta3d.dimension_3d = true;
        meta3d.room_depth_m = 4.0;
        meta3d.dz_m = 3.0 / 128.0;
        meta3d.grid = 128;
        meta3d.face_materials = "床: カーペット, 天井: コンクリート".to_string();
        meta3d.source_cell3d = (32.0, 64.0, 20.0);
        meta3d.listener_cells3d = vec![(100, 64, 20), (10, 10, 10)];
        let csv3d = response_csv(&meta3d, &pts, None, &listeners, &average);
        assert!(csv3d.contains("acoustic analysis export (3D)"));
        assert!(csv3d.contains("# room: 6.00 m (W) x 4.00 m (D) x 4.00 m (H), grid: 128^3"));
        assert!(csv3d.contains("# face_materials: 床: カーペット"));
        assert!(csv3d.contains("# listener 1 L1 cell (100, 64, 20):"));

        let wcsv = waveform_csv(&[0.0, 0.5, -0.5], 0.001);
        assert!(wcsv.starts_with("time_s,listener1\n"));
        assert!(wcsv.contains("0.001000,0.500000"));
        let wcsv2 = waveform_csv_multi(&[&[0.0, 0.5], &[1.0, -1.0, 0.25]], 0.001);
        assert!(wcsv2.starts_with("time_s,listener1,listener2\n"));
        assert!(wcsv2.contains("0.002000,0.000000,0.250000"));
    }

    #[test]
    fn png_write_produces_valid_file() {
        let rgba = vec![128u8; 4 * 4 * 4];
        let path = std::env::temp_dir().join("hss_test_image.png");
        write_png(&path, &rgba, 4, 4).expect("write png");
        let bytes = std::fs::read(&path).expect("read png");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let _ = std::fs::remove_file(&path);
        assert!(write_png(&path, &[0u8; 3], 4, 4).is_err());
    }
}
