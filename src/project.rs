//! Project save / load (v0.4, format v2 in v0.5): the whole GUI
//! state persisted as one JSON document (see DESIGN.md
//! "プロジェクトファイル形式").
//!
//! Format:
//! - `version` field (currently 2). Version 1 files (v0.4) are
//!   accepted and migrated: the single absorption slider becomes
//!   the custom material (all bands = old value), painted walls
//!   get that material, and the single listener becomes the
//!   listener list. Unknown versions return an error; the app
//!   shows it in the status line instead of panicking.
//! - The obstacle bitmap is shared by all modules in the app (one
//!   `obstacles` array), so it is stored once: grid*grid bytes, one per
//!   cell (0 = free, 1 = wall), base64-encoded (standard alphabet,
//!   with padding).
//! - The material map (v2) is stored the same way: grid*grid
//!   bytes of material ids, meaningful on wall cells.
//! - Acoustic source/listener positions are stored in grid-cell
//!   coordinates, exactly as the app keeps them.

use serde::{Deserialize, Serialize};

pub const PROJECT_VERSION: u32 = 2;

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

fn default_true() -> bool {
    true
}

fn default_particle_count() -> u32 {
    10_000
}

fn default_particle_lifetime() -> f32 {
    4.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluidState {
    pub dye_dissipation: f32,
    pub vel_dissipation: f32,
    pub splat_radius: f32,
    /// Tracer particles (v0.5; defaults keep v1 files loadable).
    #[serde(default = "default_true")]
    pub particles_on: bool,
    #[serde(default = "default_particle_count")]
    pub particle_count: u32,
    #[serde(default = "default_particle_lifetime")]
    pub particle_lifetime: f32,
    #[serde(default = "default_true")]
    pub particle_color_speed: bool,
}

/// One wall material in the project file (v2): name + octave-band
/// absorption coefficients [125, 250, 500, 1k, 2k, 4k] Hz.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialState {
    pub name: String,
    pub alpha: [f32; 6],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticState {
    pub room_width_m: f32,
    pub room_height_m: f32,
    /// v1 single absorption slider. Kept for parsing v1 files;
    /// v2 ignores it (migration turns it into the custom material).
    #[serde(default)]
    pub absorption: f32,
    /// "pulse" or "sine".
    pub source_mode: String,
    pub sine_freq_hz: f32,
    pub step_budget: u32,
    pub source_pos: [f32; 2],
    /// v1 single listener position (v2 uses `listeners`).
    #[serde(default)]
    pub listener_pos: [u32; 2],
    /// Listener positions (v2, 1..=4 entries).
    #[serde(default)]
    pub listeners: Vec<[u32; 2]>,
    /// Material table (v2).
    #[serde(default)]
    pub materials: Vec<MaterialState>,
    /// Material id used at the outer boundary (v2).
    #[serde(default)]
    pub outer_material: usize,
    /// Base64 of grid*grid material-id bytes (v2).
    #[serde(default)]
    pub material_map_b64: String,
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
    /// obstacle/material size mismatch) is an Err with a
    /// user-facing message. Version 1 files are migrated to v2.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let mut p: ProjectFile =
            serde_json::from_str(text).map_err(|e| format!("プロジェクトファイルを読み取れません: {e}"))?;
        if p.version != 1 && p.version != PROJECT_VERSION {
            return Err(format!(
                "未対応のプロジェクト形式です (version {}、対応は 1〜{})",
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
        if p.version == 1 {
            p.migrate_v1(&bytes);
        }
        // v2 validation (also covers migrated v1 files).
        if p.acoustic.materials.is_empty() {
            return Err("材質データがありません".to_string());
        }
        if p.acoustic.outer_material >= p.acoustic.materials.len() {
            return Err("外周材質の指定が不正です".to_string());
        }
        let map = base64_decode(&p.acoustic.material_map_b64)
            .map_err(|e| format!("材質マップが壊れています: {e}"))?;
        if map.len() != expected {
            return Err(format!(
                "材質マップのサイズがグリッドと一致しません ({} bytes, グリッド {} は {} bytes)",
                map.len(),
                p.grid,
                expected
            ));
        }
        if map.iter().any(|&id| (id as usize) >= p.acoustic.materials.len()) {
            return Err("材質マップに未定義の材質IDが含まれています".to_string());
        }
        if p.acoustic.listeners.is_empty() {
            p.acoustic.listeners = vec![p.acoustic.listener_pos];
        }
        p.acoustic.listeners.truncate(crate::acoustic::MAX_LISTENERS);
        Ok(p)
    }

    /// Migrate a v1 project (single absorption slider, single
    /// listener) to v2 in place: the old absorption becomes the
    /// custom material (all bands equal), every painted wall gets
    /// that material, the outer boundary uses it too, and the
    /// single listener becomes a one-element list.
    fn migrate_v1(&mut self, obstacle_bytes: &[u8]) {
        let old_absorption = self.acoustic.absorption.clamp(0.0, 1.0);
        let mut materials: Vec<MaterialState> = crate::acoustic::material_presets()
            .iter()
            .map(|m| MaterialState {
                name: m.name.clone(),
                alpha: m.alpha,
            })
            .collect();
        let custom = crate::acoustic::CUSTOM_MATERIAL_INDEX;
        materials[custom].alpha = [old_absorption; 6];
        self.acoustic.materials = materials;
        self.acoustic.outer_material = custom;
        let map: Vec<u8> = obstacle_bytes
            .iter()
            .map(|&b| if b > 0 { custom as u8 } else { 0 })
            .collect();
        self.acoustic.material_map_b64 = base64_encode(&map);
        self.acoustic.listeners = vec![self.acoustic.listener_pos];
        self.version = PROJECT_VERSION;
    }

    /// Decode the stored obstacle bitmap to the app's f32 array.
    pub fn obstacles(&self) -> Vec<f32> {
        base64_decode(&self.obstacles_b64)
            .unwrap_or_default()
            .iter()
            .map(|&b| if b > 0 { 1.0 } else { 0.0 })
            .collect()
    }

    /// Decode the stored material map (one material id per cell).
    pub fn material_map(&self) -> Vec<u8> {
        base64_decode(&self.acoustic.material_map_b64).unwrap_or_default()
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

/// Encode the per-cell material map (one material id byte per cell).
pub fn encode_material_map(map: &[u8]) -> String {
    base64_encode(map)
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
        let mut material_map = vec![0u8; (grid * grid) as usize];
        material_map[0] = 4; // carpet
        material_map[100] = 5; // absorber panel
        material_map[(grid * grid - 1) as usize] = 1; // glass
        let materials: Vec<MaterialState> = crate::acoustic::material_presets()
            .iter()
            .map(|m| MaterialState {
                name: m.name.clone(),
                alpha: m.alpha,
            })
            .collect();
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
                particles_on: true,
                particle_count: 50_000,
                particle_lifetime: 6.5,
                particle_color_speed: false,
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
                listeners: vec![[48, 32], [20, 10], [60, 60]],
                materials,
                outer_material: 3,
                material_map_b64: encode_material_map(&material_map),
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
        // Material map and listeners survive too.
        let map = q.material_map();
        assert_eq!(map.len(), 64 * 64);
        assert_eq!(map[0], 4);
        assert_eq!(map[100], 5);
        assert_eq!(map[64 * 64 - 1], 1);
        assert_eq!(q.acoustic.listeners, vec![[48, 32], [20, 10], [60, 60]]);
        assert_eq!(q.acoustic.outer_material, 3);
    }

    #[test]
    fn project_v1_migrates_absorption_to_custom_material() {
        // A minimal v1 file as written by v0.4 (no v2 fields).
        let grid = 4u32;
        let mut obstacles = vec![0.0f32; (grid * grid) as usize];
        obstacles[5] = 1.0;
        obstacles[6] = 1.0;
        let v1 = serde_json::json!({
            "version": 1,
            "module": "acoustic",
            "grid": grid,
            "backend": "auto",
            "quality": {
                "fluid_jacobi": 20, "fluid_substeps": 1, "wave_substeps": 1,
                "vorticity_on": false, "vorticity_strength": 2.0
            },
            "wave": {
                "damping": 0.996, "speed": 0.45, "oscillator": false,
                "osc_freq": 1.0, "source_pos": [1.0, 2.0], "brush_radius": 6.0
            },
            "fluid": {
                "dye_dissipation": 0.995, "vel_dissipation": 0.999, "splat_radius": 10.0
            },
            "acoustic": {
                "room_width_m": 5.0, "room_height_m": 5.0, "absorption": 0.35,
                "source_mode": "pulse", "sine_freq_hz": 440.0, "step_budget": 50,
                "source_pos": [1.0, 2.0], "listener_pos": [3, 2]
            },
            "obstacles_b64": encode_obstacles(&obstacles)
        });
        let p = ProjectFile::from_json(&v1.to_string()).expect("v1 must load");
        assert_eq!(p.version, PROJECT_VERSION);
        // Old absorption 0.35 -> custom material with all bands 0.35.
        let custom = crate::acoustic::CUSTOM_MATERIAL_INDEX;
        assert_eq!(p.acoustic.materials.len(), 9);
        assert_eq!(p.acoustic.materials[custom].alpha, [0.35; 6]);
        assert_eq!(p.acoustic.outer_material, custom);
        // Painted walls get the custom material; free cells stay 0.
        let map = p.material_map();
        assert_eq!(map[5], custom as u8);
        assert_eq!(map[6], custom as u8);
        assert_eq!(map[0], 0);
        // Single listener becomes a one-element list.
        assert_eq!(p.acoustic.listeners, vec![[3, 2]]);
        // Particle fields fall back to defaults.
        assert!(p.fluid.particles_on);
        assert_eq!(p.fluid.particle_count, 10_000);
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
