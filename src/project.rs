//! Project save / load (v0.4): the whole GUI state persisted as one
//! JSON document (see DESIGN.md "プロジェクトファイル形式").
//!
//! Format:
//! - `version` field (= PROJECT_VERSION). Loading a file whose version
//!   is unknown returns an error; the app shows it in the status line
//!   instead of panicking.
//! - The obstacle bitmap is shared by all modules in the app (one
//!   `obstacles` array), so it is stored once: grid*grid bytes, one per
//!   cell (0 = free, 1 = wall), base64-encoded (standard alphabet,
//!   with padding).
//! - Acoustic source/listener positions are stored in grid-cell
//!   coordinates, exactly as the app keeps them.

use serde::{Deserialize, Serialize};

pub const PROJECT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QualityState {
    pub fluid_jacobi: u32,
    pub fluid_substeps: u32,
    pub wave_substeps: u32,
    pub vorticity_on: bool,
    pub vorticity_strength: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaveState {
    pub damping: f32,
    pub speed: f32,
    pub oscillator: bool,
    pub osc_freq: f32,
    pub source_pos: [f32; 2],
    pub brush_radius: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluidState {
    pub dye_dissipation: f32,
    pub vel_dissipation: f32,
    pub splat_radius: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticState {
    pub room_width_m: f32,
    pub room_height_m: f32,
    pub absorption: f32,
    /// "pulse" or "sine".
    pub source_mode: String,
    pub sine_freq_hz: f32,
    pub step_budget: u32,
    pub source_pos: [f32; 2],
    pub listener_pos: [u32; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectFile {
    pub version: u32,
    /// "wave" | "fluid" | "acoustic".
    pub module: String,
    pub grid: u32,
    /// "auto" | "gpu" | "cpu".
    pub backend: String,
    pub quality: QualityState,
    pub wave: WaveState,
    pub fluid: FluidState,
    pub acoustic: AcousticState,
    /// Base64 of grid*grid bytes (0/1) — the shared obstacle bitmap.
    pub obstacles_b64: String,
}

impl ProjectFile {
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("JSON化に失敗: {e}"))
    }

    /// Parse and validate. Any problem (bad JSON, unknown version,
    /// obstacle size mismatch) is an Err with a user-facing message.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let p: ProjectFile =
            serde_json::from_str(text).map_err(|e| format!("プロジェクトファイルを読み取れません: {e}"))?;
        if p.version != PROJECT_VERSION {
            return Err(format!(
                "未対応のプロジェクト形式です (version {}、対応は {})",
                p.version, PROJECT_VERSION
            ));
        }
        let bytes = base64_decode(&p.obstacles_b64)
            .map_err(|e| format!("障害物データが壊れています: {e}"))?;
        let expected = (p.grid as usize) * (p.grid as usize);
        if bytes.len() != expected {
            return Err(format!(
                "障害物データのサイズがグリッドと一致しません ({} bytes, グリッド {} は {} bytes)",
                bytes.len(),
                p.grid,
                expected
            ));
        }
        Ok(p)
    }

    /// Decode the stored obstacle bitmap to the app's f32 array.
    pub fn obstacles(&self) -> Vec<f32> {
        base64_decode(&self.obstacles_b64)
            .unwrap_or_default()
            .iter()
            .map(|&b| if b > 0 { 1.0 } else { 0.0 })
            .collect()
    }
}

/// Encode the app's f32 obstacle array (values > 0.5 are walls).
pub fn encode_obstacles(obstacles: &[f32]) -> String {
    let bytes: Vec<u8> = obstacles
        .iter()
        .map(|&v| if v > 0.5 { 1u8 } else { 0u8 })
        .collect();
    base64_encode(&bytes)
}

// ------------------------------------------------------------------
// Minimal base64 (standard alphabet, padded) — avoids an extra crate
// for this one use.
// ------------------------------------------------------------------

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0] as u32,
            *chunk.get(1).unwrap_or(&0) as u32,
            *chunk.get(2).unwrap_or(&0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(B64_ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(B64_ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

pub fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.len() % 4 != 0 {
        return Err("base64 length is not a multiple of 4".into());
    }
    let mut rev = [255u8; 256];
    for (i, &c) in B64_ALPHABET.iter().enumerate() {
        rev[c as usize] = i as u8;
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks(4) {
        let mut vals = [0u32; 4];
        let mut pad = 0;
        for (i, &c) in chunk.iter().enumerate() {
            if c == b'=' {
                pad += 1;
            } else {
                let v = rev[c as usize];
                if v == 255 {
                    return Err(format!("invalid base64 character: {}", c as char));
                }
                vals[i] = v as u32;
            }
        }
        let n = (vals[0] << 18) | (vals[1] << 12) | (vals[2] << 6) | vals[3];
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_project() -> ProjectFile {
        let grid = 64u32;
        let mut obstacles = vec![0.0f32; (grid * grid) as usize];
        obstacles[0] = 1.0;
        obstacles[100] = 1.0;
        obstacles[(grid * grid - 1) as usize] = 1.0;
        ProjectFile {
            version: PROJECT_VERSION,
            module: "acoustic".to_string(),
            grid,
            backend: "cpu".to_string(),
            quality: QualityState {
                fluid_jacobi: 40,
                fluid_substeps: 2,
                wave_substeps: 4,
                vorticity_on: true,
                vorticity_strength: 2.5,
            },
            wave: WaveState {
                damping: 0.99,
                speed: 0.3,
                oscillator: true,
                osc_freq: 2.5,
                source_pos: [10.0, 20.0],
                brush_radius: 8.0,
            },
            fluid: FluidState {
                dye_dissipation: 0.99,
                vel_dissipation: 0.998,
                splat_radius: 12.0,
            },
            acoustic: AcousticState {
                room_width_m: 6.0,
                room_height_m: 4.0,
                absorption: 0.35,
                source_mode: "sine".to_string(),
                sine_freq_hz: 250.0,
                step_budget: 200,
                source_pos: [16.0, 32.0],
                listener_pos: [48, 32],
            },
            obstacles_b64: encode_obstacles(&obstacles),
        }
    }

    #[test]
    fn project_json_round_trip() {
        let p = sample_project();
        let json = p.to_json().expect("serialize");
        let q = ProjectFile::from_json(&json).expect("deserialize");
        assert_eq!(p, q, "all persisted fields must survive the round trip");
        // Obstacle bitmap decodes back to the same cells.
        let obs = q.obstacles();
        assert_eq!(obs.len(), 64 * 64);
        assert_eq!(obs[0], 1.0);
        assert_eq!(obs[100], 1.0);
        assert_eq!(obs[64 * 64 - 1], 1.0);
        assert_eq!(obs.iter().filter(|&&v| v > 0.5).count(), 3);
    }

    #[test]
    fn project_rejects_unknown_version_and_bad_size() {
        let mut p = sample_project();
        p.version = 999;
        let json = serde_json::to_string(&p).unwrap();
        assert!(ProjectFile::from_json(&json).is_err());

        let mut p2 = sample_project();
        p2.obstacles_b64 = base64_encode(&[0u8; 10]); // wrong size for 64x64
        let json2 = serde_json::to_string(&p2).unwrap();
        assert!(ProjectFile::from_json(&json2).is_err());

        assert!(ProjectFile::from_json("not json").is_err());
    }

    #[test]
    fn base64_round_trip_edge_cases() {
        for data in [
            Vec::new(),
            vec![1u8],
            vec![1, 2],
            vec![1, 2, 3],
            (0..=255u8).collect::<Vec<u8>>(),
        ] {
            let enc = base64_encode(&data);
            let dec = base64_decode(&enc).expect("decode");
            assert_eq!(data, dec);
        }
        assert_eq!(base64_encode(b"Hi"), "SGk=");
        assert_eq!(base64_decode("SGk=").unwrap(), b"Hi");
    }
}
