//! Analysis export (v0.4): frequency-response CSV, listener-waveform
//! WAV / CSV, and display PNG. All formats are written from plain
//! functions here so they can be unit-tested headlessly; the app only
//! adds the file dialogs (rfd) and the data gathering.

use std::path::Path;

use crate::acoustic::BandRt60;

/// Physical context written into every export's header so a file stays
/// interpretable outside the app (reports, spreadsheets).
#[derive(Clone, Copy, Debug)]
pub struct AnalysisMeta {
    pub room_width_m: f32,
    pub room_height_m: f32,
    pub grid: u32,
    pub dx_m: f32,
    pub dy_m: f32,
    pub dt_s: f32,
    pub f_max_hz: f32,
    pub absorption: f32,
    /// Source position in grid-cell coordinates.
    pub source_cell: (f32, f32),
    /// Listener position in grid cells.
    pub listener_cell: (u32, u32),
}

fn meta_header(meta: &AnalysisMeta) -> String {
    format!(
        "# Hybrid Sim Studio v{} acoustic analysis export\n\
         # room: {:.2} m x {:.2} m, grid: {} x {}\n\
         # dx: {:.3} mm, dy: {:.3} mm, dt: {:.3} us, sample_rate: {:.1} Hz\n\
         # f_max: {:.1} Hz (10 points per wavelength)\n\
         # absorption: {:.2}\n\
         # source_cell: ({:.1}, {:.1}), listener_cell: ({}, {})\n",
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
        meta.absorption,
        meta.source_cell.0,
        meta.source_cell.1,
        meta.listener_cell.0,
        meta.listener_cell.1,
    )
}

/// Frequency-response CSV: header comments (incl. the octave-band
/// RT60 table and the broadband RT60), then `freq_hz,db` rows, with a
/// `reference_db` column when a stored A/B reference curve is given.
/// Reference values are matched to the nearest frequency point.
pub fn response_csv(
    meta: &AnalysisMeta,
    points: &[(f32, f32)],
    reference: Option<&[(f32, f32)]>,
    bands: &[BandRt60],
    broadband_rt60: Option<f32>,
) -> String {
    let mut out = meta_header(meta);
    match broadband_rt60 {
        Some(t) => out.push_str(&format!("# rt60_broadband_s: {t:.3}\n")),
        None => out.push_str("# rt60_broadband_s: not_measurable\n"),
    }
    out.push_str("# octave_rt60:\n");
    for b in bands {
        if !b.included {
            out.push_str(&format!("#   {:.0} Hz: excluded (>= f_max)\n", b.center_hz));
        } else {
            match b.rt60 {
                Some(t) => out.push_str(&format!("#   {:.0} Hz: {:.3} s\n", b.center_hz, t)),
                None => out.push_str(&format!("#   {:.0} Hz: not_measurable\n", b.center_hz)),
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
pub fn waveform_csv(signal: &[f32], dt_s: f32) -> String {
    let mut out = String::with_capacity(signal.len() * 24);
    out.push_str("time_s,pressure\n");
    for (i, &v) in signal.iter().enumerate() {
        out.push_str(&format!("{:.6},{:.6}\n", i as f32 * dt_s, v));
    }
    out
}

/// Write the listener waveform as a 16-bit mono WAV. The sample rate
/// is 1/dt rounded to the nearest integer (the FDTD step rate). f32
/// samples are clamped to [-1, 1] and scaled to i16.
pub fn write_wav(path: &Path, signal: &[f32], sample_rate_hz: f32) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate_hz.round().max(1.0) as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| format!("WAVを開けません: {e}"))?;
    for &v in signal {
        let s = (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        writer
            .write_sample(s)
            .map_err(|e| format!("WAV書き込みに失敗: {e}"))?;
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
            absorption: 0.2,
            source_cell: (64.0, 128.0),
            listener_cell: (400, 256),
        };
        let pts = vec![(100.0, -3.0), (1000.0, 0.0)];
        let csv = response_csv(&meta, &pts, None, &[], Some(0.85));
        assert!(csv.contains("# room: 6.00 m x 4.00 m"));
        assert!(csv.contains("rt60_broadband_s: 0.850"));
        assert!(csv.contains("freq_hz,db\n"));
        assert!(csv.contains("1000.00,0.000"));
        let csv_ref = response_csv(&meta, &pts, Some(&pts), &[], None);
        assert!(csv_ref.contains("freq_hz,db,reference_db"));

        let wcsv = waveform_csv(&[0.0, 0.5, -0.5], 0.001);
        assert!(wcsv.starts_with("time_s,pressure\n"));
        assert!(wcsv.contains("0.001000,0.500000"));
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
