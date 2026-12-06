//! Project save / load (v0.4, format v2 in v0.5, v3 in v0.6,
//! v4 in v0.7): the whole GUI state persisted as one JSON
//! document (see DESIGN.md "プロジェクトファイル形式").
//!
//! Format:
//! - `version` field (currently 4). Version 1 files (v0.4) are
//!   accepted and migrated: the single absorption slider becomes
//!   the custom material (all bands = old value), painted walls
//!   get that material, and the single listener becomes the
//!   listener list. Version 2 files (v0.5) load as 2D projects.
//!   Versions 1-3 have no emitters: they load with an empty
//!   emitter list (the app substitutes one disabled default
//!   emitter so the UI always has a slot to edit). Unknown
//!   versions return an error; the app shows it in the status
//!   line instead of panicking.
//! - The obstacle bitmap is shared by all modules in the app (one
//!   `obstacles` array), so it is stored once: grid*grid bytes, one per
//!   cell (0 = free, 1 = wall), base64-encoded (standard alphabet,
//!   with padding).
//! - The material map (v2) is stored the same way: grid*grid
//!   bytes of material ids, meaningful on wall cells.
//! - Acoustic source/listener positions are stored in grid-cell
//!   coordinates, exactly as the app keeps them.
//! - 3D state (v3): dimension flag, room depth, 3D grid size, the
//!   voxel map run-length encoded then base64 (a mostly-air
//!   256^3 volume stays a few KB instead of 16 MB of raw bytes),
//!   the six room-face materials, and 3D source/listener cells.
//!   Voxel bytes: 0 = air, v > 0 = wall with material id v - 1.
//!   RLE record format: repeated (value: u8, run_length: u32
//!   little-endian) pairs covering the volume in x,y,z order.

use serde::{Deserialize, Serialize};

pub const PROJECT_VERSION: u32 = 4;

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
    /// Fluid emitters (v4; v1-v3 files default to an empty list,
    /// which the app turns into one disabled default emitter).
    #[serde(default)]
    pub emitters: Vec<crate::fluid::Emitter>,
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
    /// "2d" or "3d" (v3; v1/v2 files default to "2d").
    #[serde(default = "default_dimension")]
    pub dimension: String,
    /// Room depth in metres (v3, 3D mode; y extent).
    #[serde(default = "default_room_depth")]
    pub room_depth_m: f32,
    /// 3D grid edge length (v3; one of 64/96/128/192/256).
    #[serde(default = "default_grid3d")]
    pub grid3d: u32,
    /// Base64 of the RLE-encoded voxel map (v3, grid3d^3 voxels).
    #[serde(default)]
    pub voxels_rle_b64: String,
    /// Room-face material ids [x-, x+, y-, y+, z-, z+] (v3).
    #[serde(default)]
    pub face_materials: Vec<usize>,
    /// 3D source position in voxel coordinates (v3).
    #[serde(default)]
    pub source_pos3d: [f32; 3],
    /// 3D listener positions in voxel coordinates (v3, 1..=4).
    #[serde(default)]
    pub listeners3d: Vec<[u32; 3]>,
    /// Slice plane for the 3D view: "xy" | "xz" | "yz" (v3).
    #[serde(default = "default_slice_plane")]
    pub slice_plane: String,
    /// Slice index along the out-of-plane axis (v3).
    #[serde(default)]
    pub slice_index: u32,
}

fn default_dimension() -> String {
    "2d".to_string()
}

fn default_room_depth() -> f32 {
    5.0
}

fn default_grid3d() -> u32 {
    128
}

fn default_slice_plane() -> String {
    "xy".to_string()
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
    /// obstacle/material/voxel size mismatch) is an Err with a
    /// user-facing message. Version 1 files are migrated (via the
    /// v2 material model) and v1/v2 files load as 2D projects.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let mut p: ProjectFile =
            serde_json::from_str(text).map_err(|e| format!("プロジェクトファイルを読み取れません: {e}"))?;
        if p.version == 0 || p.version > PROJECT_VERSION {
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
        // v4: at most MAX_EMITTERS emitters.
        p.fluid.emitters.truncate(crate::fluid::MAX_EMITTERS);
        // v3 (3D) validation. v1/v2 files have dimension "2d" by
        // default and skip this entirely.
        if p.acoustic.dimension == "3d" {
            if !crate::acoustic::GRID3D_SIZES.contains(&p.acoustic.grid3d) {
                return Err(format!(
                    "3Dグリッドサイズが不正です ({})",
                    p.acoustic.grid3d
                ));
            }
            let n = p.acoustic.grid3d as usize;
            let voxels = p.voxels()?;
            if voxels.len() != n * n * n {
                return Err(format!(
                    "ボクセルデータのサイズがグリッドと一致しません ({} voxels, グリッド {} は {} voxels)",
                    voxels.len(),
                    p.acoustic.grid3d,
                    n * n * n
                ));
            }
            if voxels
                .iter()
                .any(|&v| v > 0 && (v as usize - 1) >= p.acoustic.materials.len())
            {
                return Err("ボクセルデータに未定義の材質IDが含まれています".to_string());
            }
            if p.acoustic.face_materials.len() != 6 {
                p.acoustic.face_materials = vec![p.acoustic.outer_material; 6];
            }
            if p
                .acoustic
                .face_materials
                .iter()
                .any(|&f| f >= p.acoustic.materials.len())
            {
                return Err("部屋面の材質指定が不正です".to_string());
            }
            p.acoustic.listeners3d.truncate(crate::acoustic::MAX_LISTENERS);
        } else if p.acoustic.dimension != "2d" {
            return Err(format!(
                "次元指定が不正です ({})",
                p.acoustic.dimension
            ));
        }
        p.version = PROJECT_VERSION;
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

    /// Decode the stored 3D voxel map (RLE + base64). An empty
    /// stored string (2D projects) decodes to an empty map.
    pub fn voxels(&self) -> Result<Vec<u8>, String> {
        if self.acoustic.voxels_rle_b64.is_empty() {
            return Ok(Vec::new());
        }
        let rle = base64_decode(&self.acoustic.voxels_rle_b64)
            .map_err(|e| format!("ボクセルデータが壊れています: {e}"))?;
        rle_decode(&rle).map_err(|e| format!("ボクセルデータが壊れています: {e}"))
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

/// Encode the 3D voxel map as base64 of RLE bytes (v3).
pub fn encode_voxels(voxels: &[u8]) -> String {
    base64_encode(&rle_encode(voxels))
}

// ------------------------------------------------------------------
// Run-length encoding for the voxel map (v3): repeated records of
// (value: u8, run_length: u32 little-endian). A mostly-air volume
// compresses to a handful of records.
// ------------------------------------------------------------------

pub fn rle_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        let value = data[i];
        let mut run: u32 = 1;
        while i + (run as usize) < data.len() && data[i + run as usize] == value {
            run += 1;
        }
        out.push(value);
        out.extend_from_slice(&run.to_le_bytes());
        i += run as usize;
    }
    out
}

pub fn rle_decode(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() % 5 != 0 {
        return Err("RLE length is not a multiple of 5".into());
    }
    let mut out = Vec::new();
    for rec in data.chunks(5) {
        let value = rec[0];
        let run = u32::from_le_bytes([rec[1], rec[2], rec[3], rec[4]]) as usize;
        if run == 0 {
            return Err("RLE run length is zero".into());
        }
        out.resize(out.len() + run, value);
    }
    Ok(out)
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

    /// 64^3 voxel map with a wall slab and a few scattered walls
    /// (material ids stored as id + 1; 0 = air).
    fn sample_voxels() -> Vec<u8> {
        let n = 64usize;
        let mut voxels = vec![0u8; n * n * n];
        // Wall slab at y = 10 with material 4 (carpet) -> byte 5.
        for z in 0..n {
            for x in 0..n {
                voxels[(z * n + 10) * n + x] = 5;
            }
        }
        voxels[0] = 1; // material 0
        voxels[n * n * n - 1] = 9; // material 8 (custom)
        voxels
    }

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
                emitters: vec![
                    {
                        let mut e =
                            crate::fluid::Emitter::new(10.0, 32.0, [1.0, 0.45, 0.15]);
                        e.angle_deg = 30.0;
                        e.speed = 120.0;
                        e.radius = 5.0;
                        e.dye_amount = 1.5;
                        e
                    },
                    {
                        let mut e =
                            crate::fluid::Emitter::new(50.0, 20.0, [0.2, 0.6, 1.0]);
                        e.enabled = false;
                        e.angle_deg = 180.0;
                        e.pulse = true;
                        e.period_s = 2.5;
                        e.duty = 0.25;
                        e
                    },
                ],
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
                dimension: "3d".to_string(),
                room_depth_m: 5.5,
                grid3d: 64,
                voxels_rle_b64: encode_voxels(&sample_voxels()),
                face_materials: vec![0, 1, 2, 3, 4, 5],
                source_pos3d: [16.0, 32.0, 20.0],
                listeners3d: vec![[48, 32, 20], [10, 10, 10]],
                slice_plane: "xz".to_string(),
                slice_index: 21,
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
        // Emitters (v4) survive the round trip.
        assert_eq!(q.fluid.emitters.len(), 2);
        assert_eq!(q.fluid.emitters[0].angle_deg, 30.0);
        assert_eq!(q.fluid.emitters[0].speed, 120.0);
        assert!(!q.fluid.emitters[1].enabled);
        assert!(q.fluid.emitters[1].pulse);
        assert_eq!(q.fluid.emitters[1].duty, 0.25);
        // 3D state (v3) survives the round trip too.
        assert_eq!(q.acoustic.dimension, "3d");
        assert_eq!(q.acoustic.grid3d, 64);
        assert_eq!(q.acoustic.face_materials, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(q.acoustic.listeners3d, vec![[48, 32, 20], [10, 10, 10]]);
        assert_eq!(q.acoustic.slice_plane, "xz");
        assert_eq!(q.acoustic.slice_index, 21);
        let voxels = q.voxels().expect("voxels decode");
        assert_eq!(voxels, sample_voxels());
    }

    #[test]
    fn rle_round_trip_and_compression() {
        // Empty, single value, alternating, and long runs.
        for data in [
            Vec::new(),
            vec![7u8],
            vec![1u8, 2, 1, 2, 1, 2],
            vec![0u8; 100_000],
            {
                let mut v = vec![0u8; 5000];
                v.extend([3u8; 17]);
                v.extend([0u8; 999]);
                v.push(9);
                v
            },
        ] {
            let enc = rle_encode(&data);
            let dec = rle_decode(&enc).expect("decode");
            assert_eq!(data, dec);
        }
        // A mostly-air 256^3 volume must stay tiny.
        let big = vec![0u8; 256 * 256 * 256];
        let enc = rle_encode(&big);
        assert_eq!(enc.len(), 5, "one run record for an empty volume");
        assert_eq!(rle_decode(&enc).unwrap().len(), big.len());
        // Malformed input is an error, not a panic.
        assert!(rle_decode(&[1, 2, 3]).is_err());
        assert!(rle_decode(&[1, 0, 0, 0, 0]).is_err()); // zero run
    }

    #[test]
    fn project_v2_loads_as_2d() {
        // A v2 file (v0.5): strip every v3 field from the JSON.
        let p = sample_project();
        let mut v = serde_json::to_value(&p).unwrap();
        v["version"] = serde_json::json!(2);
        let ac = v["acoustic"].as_object_mut().unwrap();
        for key in [
            "dimension",
            "room_depth_m",
            "grid3d",
            "voxels_rle_b64",
            "face_materials",
            "source_pos3d",
            "listeners3d",
            "slice_plane",
            "slice_index",
        ] {
            ac.remove(key);
        }
        let q = ProjectFile::from_json(&v.to_string()).expect("v2 must load");
        assert_eq!(q.version, PROJECT_VERSION);
        assert_eq!(q.acoustic.dimension, "2d");
        assert_eq!(q.acoustic.grid3d, 128);
        assert!(q.voxels().unwrap().is_empty());
        assert_eq!(q.acoustic.listeners, vec![[48, 32], [20, 10], [60, 60]]);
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
    fn project_v3_loads_with_no_emitters() {
        // A v3 file (v0.6): no emitters key in the fluid state.
        let p = sample_project();
        let mut v = serde_json::to_value(&p).unwrap();
        v["version"] = serde_json::json!(3);
        v["fluid"].as_object_mut().unwrap().remove("emitters");
        let q = ProjectFile::from_json(&v.to_string()).expect("v3 must load");
        assert_eq!(q.version, PROJECT_VERSION);
        assert!(q.fluid.emitters.is_empty(), "v3 files load with an empty emitter list");
        assert_eq!(q.acoustic.dimension, "3d");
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
