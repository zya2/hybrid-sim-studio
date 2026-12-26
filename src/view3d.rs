//! 3D acoustic view/editing helpers (v0.8): software projection,
//! marker-drag unprojection, surface-voxel extraction, box editing
//! and layout/room presets.
//!
//! Axis convention (unchanged since v0.6, see DESIGN.md):
//! x = room width, y = room depth, z = room height. Positions in
//! this module are in metres from the room corner (0,0,0) unless a
//! function says otherwise; voxel coordinates are cell indices.
//!
//! Everything here is pure CPU math with no wgpu/egui dependency so
//! it can be unit-tested headless and behaves identically on the
//! GPU and CPU solver backends. The egui painter drawing that uses
//! these helpers lives in app.rs.

use crate::acoustic::SlicePlane;

/// Maximum obstacle boxes drawn in the 3D view. Beyond this the
/// surface-voxel list is stride-sampled and the UI shows
/// 「表示間引き中」.
pub const MAX_DRAWN_BOXES: usize = 40_000;

/// A point/vector in room coordinates (metres).
pub type Vec3 = [f32; 3];

/// Orbit camera for the 3D view (app state only, not saved).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Rotation about the vertical (z) axis, radians.
    pub yaw: f32,
    /// Tilt about the camera-right axis, radians. Positive looks
    /// down at the room from above.
    pub pitch: f32,
    /// Zoom factor (1.0 = room fits the view).
    pub zoom: f32,
    /// Screen-space pan offset in points.
    pub pan: [f32; 2],
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: -0.65,
            pitch: 0.55,
            zoom: 1.0,
            pan: [0.0, 0.0],
        }
    }
}

impl Camera {
    pub const PITCH_LIMIT: f32 = 1.45;
    pub const ZOOM_MIN: f32 = 0.25;
    pub const ZOOM_MAX: f32 = 6.0;

    pub fn orbit(&mut self, dx_pt: f32, dy_pt: f32) {
        self.yaw -= dx_pt * 0.008;
        self.pitch = (self.pitch + dy_pt * 0.008).clamp(-Self::PITCH_LIMIT, Self::PITCH_LIMIT);
    }

    pub fn zoom_by(&mut self, factor: f32) {
        self.zoom = (self.zoom * factor).clamp(Self::ZOOM_MIN, Self::ZOOM_MAX);
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Rotate a room-centred vector into camera space.
    /// Returns (right, away, up): screen x = right, screen y = -up,
    /// depth = away (larger = farther from the viewer).
    pub fn rotate(&self, p: Vec3) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        // Yaw about z.
        let x1 = cy * p[0] - sy * p[1];
        let y1 = sy * p[0] + cy * p[1];
        let z1 = p[2];
        let (sp, cp) = self.pitch.sin_cos();
        // Pitch about the right (x1) axis.
        let y2 = cp * y1 - sp * z1;
        let z2 = sp * y1 + cp * z1;
        [x1, y2, z2]
    }

    /// Inverse of `rotate`.
    pub fn unrotate(&self, c: Vec3) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let y1 = cp * c[1] + sp * c[2];
        let z1 = -sp * c[1] + cp * c[2];
        let x1 = c[0];
        let (sy, cy) = self.yaw.sin_cos();
        [cy * x1 + sy * y1, -sy * x1 + cy * y1, z1]
    }

    /// Camera forward direction in room coordinates (unit vector
    /// pointing away from the viewer, into the screen).
    pub fn forward(&self) -> Vec3 {
        self.unrotate([0.0, 1.0, 0.0])
    }
}

/// Projection context: maps room metres to view points.
#[derive(Clone, Copy, Debug)]
pub struct Projector {
    pub camera: Camera,
    /// Room dimensions (width, depth, height) in metres.
    pub dims: Vec3,
    /// View centre in points.
    pub centre: [f32; 2],
    /// Points per metre at zoom = 1 (room diagonal fits the view).
    pub base_scale: f32,
}

impl Projector {
    pub fn new(camera: Camera, dims: Vec3, rect_min: [f32; 2], rect_size: [f32; 2]) -> Self {
        let diag = (dims[0] * dims[0] + dims[1] * dims[1] + dims[2] * dims[2])
            .sqrt()
            .max(0.001);
        let fit = rect_size[0].min(rect_size[1]) * 0.92;
        Self {
            camera,
            dims,
            centre: [
                rect_min[0] + rect_size[0] * 0.5,
                rect_min[1] + rect_size[1] * 0.5,
            ],
            base_scale: fit / diag,
        }
    }

    pub fn scale(&self) -> f32 {
        self.base_scale * self.camera.zoom
    }

    /// Room metres -> (screen point, depth). Depth larger = farther.
    pub fn project(&self, p: Vec3) -> ([f32; 2], f32) {
        let centred = [
            p[0] - self.dims[0] * 0.5,
            p[1] - self.dims[1] * 0.5,
            p[2] - self.dims[2] * 0.5,
        ];
        let c = self.camera.rotate(centred);
        let s = self.scale();
        (
            [
                self.centre[0] + self.camera.pan[0] + c[0] * s,
                self.centre[1] + self.camera.pan[1] - c[2] * s,
            ],
            c[1],
        )
    }

    /// Screen point -> ray in room metres: (origin, direction).
    /// The origin is the point on the ray at camera-space depth 0;
    /// direction is a unit vector pointing away from the viewer.
    pub fn ray(&self, screen: [f32; 2]) -> (Vec3, Vec3) {
        let s = self.scale();
        let right = (screen[0] - self.centre[0] - self.camera.pan[0]) / s;
        let up = -(screen[1] - self.centre[1] - self.camera.pan[1]) / s;
        let centred = self.camera.unrotate([right, 0.0, up]);
        let origin = [
            centred[0] + self.dims[0] * 0.5,
            centred[1] + self.dims[1] * 0.5,
            centred[2] + self.dims[2] * 0.5,
        ];
        (origin, self.camera.forward())
    }

    /// Intersect the screen ray with a plane (point + normal, room
    /// metres). None when the ray is parallel to the plane or the
    /// intersection is behind the viewer.
    pub fn unproject_to_plane(
        &self,
        screen: [f32; 2],
        plane_point: Vec3,
        plane_normal: Vec3,
    ) -> Option<Vec3> {
        let (origin, dir) = self.ray(screen);
        ray_plane(origin, dir, plane_point, plane_normal)
    }
}

/// Ray/plane intersection (room metres).
pub fn ray_plane(origin: Vec3, dir: Vec3, plane_point: Vec3, plane_normal: Vec3) -> Option<Vec3> {
    let denom = dot(dir, plane_normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let rel = sub(plane_point, origin);
    let t = dot(rel, plane_normal) / denom;
    if t < -1e4 {
        return None;
    }
    Some([
        origin[0] + dir[0] * t,
        origin[1] + dir[1] * t,
        origin[2] + dir[2] * t,
    ])
}

pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Cell-centre position in metres for voxel (x, y, z).
pub fn cell_centre_m(cell: (f32, f32, f32), dims: Vec3, n: u32) -> Vec3 {
    let n = n as f32;
    [
        (cell.0 + 0.5) / n * dims[0],
        (cell.1 + 0.5) / n * dims[1],
        (cell.2 + 0.5) / n * dims[2],
    ]
}

/// Metres -> fractional cell coordinates, clamped into the volume.
pub fn metres_to_cell(p: Vec3, dims: Vec3, n: u32) -> (f32, f32, f32) {
    let nf = n as f32;
    let conv = |v: f32, d: f32| (v / d * nf - 0.5).clamp(0.0, nf - 1.0);
    (conv(p[0], dims[0]), conv(p[1], dims[1]), conv(p[2], dims[2]))
}

// ------------------------------------------------------------------
// Obstacle surface extraction (for box drawing)
// ------------------------------------------------------------------

/// One drawable obstacle box: voxel coords + material id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceVoxel {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub material: u8,
    /// Bitmask of faces with an air neighbour (or the volume edge):
    /// bit 0 = x-, 1 = x+, 2 = y-, 3 = y+, 4 = z-, 5 = z+.
    pub exposed_faces: u8,
}

/// Extract surface voxels (wall voxels with at least one air
/// neighbour or on the volume edge). If the count exceeds `cap`,
/// the list is stride-sampled down to about `cap` entries and the
/// returned flag is true (UI shows 「表示間引き中」).
pub fn surface_voxels(voxels: &[u8], n: u32, cap: usize) -> (Vec<SurfaceVoxel>, bool) {
    let n = n as usize;
    let at = |x: i32, y: i32, z: i32| -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= n as i32 || y >= n as i32 || z >= n as i32 {
            0
        } else {
            voxels[(z as usize * n + y as usize) * n + x as usize]
        }
    };
    let mut all = Vec::new();
    for z in 0..n as i32 {
        for y in 0..n as i32 {
            for x in 0..n as i32 {
                let v = at(x, y, z);
                if v == 0 {
                    continue;
                }
                let mut faces = 0u8;
                if at(x - 1, y, z) == 0 {
                    faces |= 1 << 0;
                }
                if at(x + 1, y, z) == 0 {
                    faces |= 1 << 1;
                }
                if at(x, y - 1, z) == 0 {
                    faces |= 1 << 2;
                }
                if at(x, y + 1, z) == 0 {
                    faces |= 1 << 3;
                }
                if at(x, y, z - 1) == 0 {
                    faces |= 1 << 4;
                }
                if at(x, y, z + 1) == 0 {
                    faces |= 1 << 5;
                }
                if faces != 0 {
                    all.push(SurfaceVoxel {
                        x: x as u32,
                        y: y as u32,
                        z: z as u32,
                        material: v - 1,
                        exposed_faces: faces,
                    });
                }
            }
        }
    }
    if cap == 0 || all.len() <= cap {
        return (all, false);
    }
    let stride = (all.len() as f32 / cap as f32).ceil() as usize;
    let sampled: Vec<SurfaceVoxel> = all.into_iter().step_by(stride.max(1)).collect();
    (sampled, true)
}

// ------------------------------------------------------------------
// Box editing + layout presets
// ------------------------------------------------------------------

/// Fill (byte > 0) or clear (byte == 0) an inclusive axis-aligned
/// box of voxels. Corners may be given in any order; the box is
/// clamped to the volume. Returns the number of voxels changed.
pub fn apply_box(
    voxels: &mut [u8],
    n: u32,
    a: (i32, i32, i32),
    b: (i32, i32, i32),
    byte: u8,
) -> usize {
    let n_i = n as i32;
    let lo = (
        a.0.min(b.0).clamp(0, n_i - 1),
        a.1.min(b.1).clamp(0, n_i - 1),
        a.2.min(b.2).clamp(0, n_i - 1),
    );
    let hi = (
        a.0.max(b.0).clamp(0, n_i - 1),
        a.1.max(b.1).clamp(0, n_i - 1),
        a.2.max(b.2).clamp(0, n_i - 1),
    );
    let mut changed = 0usize;
    for z in lo.2..=hi.2 {
        for y in lo.1..=hi.1 {
            for x in lo.0..=hi.0 {
                let i = (z as usize * n as usize + y as usize) * n as usize + x as usize;
                if voxels[i] != byte {
                    voxels[i] = byte;
                    changed += 1;
                }
            }
        }
    }
    changed
}

/// One-click obstacle layouts (v0.8). All presets ADD to the
/// existing obstacles except Clear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutPreset {
    /// 柱4本: four full-height pillars.
    Pillars4,
    /// 仕切り壁（開口付き）: partition across the width with a
    /// doorway gap.
    PartitionDoor,
    /// 棚（背面）: shelf block along the back (y+) wall.
    ShelfBack,
    /// ステージ: low platform at the x- end.
    Stage,
    /// 障害物クリア: remove all obstacles (face materials kept).
    Clear,
}

impl LayoutPreset {
    pub const ALL: [LayoutPreset; 5] = [
        LayoutPreset::Pillars4,
        LayoutPreset::PartitionDoor,
        LayoutPreset::ShelfBack,
        LayoutPreset::Stage,
        LayoutPreset::Clear,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LayoutPreset::Pillars4 => "柱4本",
            LayoutPreset::PartitionDoor => "仕切り壁（開口付き）",
            LayoutPreset::ShelfBack => "棚（背面）",
            LayoutPreset::Stage => "ステージ",
            LayoutPreset::Clear => "障害物クリア",
        }
    }
}

/// Apply a layout preset with the given voxel byte (material id + 1).
/// `dims` is the room size in metres (for door/shelf/stage heights).
/// Returns the number of voxels changed.
pub fn apply_layout_preset(
    voxels: &mut [u8],
    n: u32,
    dims: Vec3,
    preset: LayoutPreset,
    byte: u8,
) -> usize {
    let ni = n as i32;
    let frac = |f: f32| -> i32 { (f * n as f32).round() as i32 };
    // Height in cells for a physical height, at least 1 cell.
    let h_cells = |m: f32| -> i32 { ((m / dims[2].max(0.1)) * n as f32).round().max(1.0) as i32 };
    match preset {
        LayoutPreset::Clear => {
            let mut changed = 0;
            for v in voxels.iter_mut() {
                if *v != 0 {
                    *v = 0;
                    changed += 1;
                }
            }
            changed
        }
        LayoutPreset::Pillars4 => {
            let half = (ni / 32).max(1); // pillar ~ n/16 square
            let mut changed = 0;
            for &cx in &[frac(0.25), frac(0.75)] {
                for &cy in &[frac(0.25), frac(0.75)] {
                    changed += apply_box(
                        voxels,
                        n,
                        (cx - half, cy - half, 0),
                        (cx + half - 1, cy + half - 1, ni - 1),
                        byte,
                    );
                }
            }
            changed
        }
        LayoutPreset::PartitionDoor => {
            let y = frac(0.5);
            let thick = (ni / 64).max(1);
            let mut changed = apply_box(
                voxels,
                n,
                (0, y, 0),
                (ni - 1, y + thick - 1, ni - 1),
                byte,
            );
            // Doorway: clear a gap ~0.9 m wide, 2.1 m high, centred
            // at 1/3 of the width.
            let door_w = (((0.9 / dims[0].max(0.1)) * n as f32).round() as i32).max(1);
            let door_cx = frac(1.0 / 3.0);
            let door_h = h_cells(2.1).min(ni);
            changed += apply_box(
                voxels,
                n,
                (door_cx - door_w / 2, y, 0),
                (door_cx - door_w / 2 + door_w - 1, y + thick - 1, door_h - 1),
                0,
            );
            changed
        }
        LayoutPreset::ShelfBack => {
            // Block against the y+ wall: 80% of the width, ~0.4 m
            // deep, ~2.0 m high.
            let depth = (((0.4 / dims[1].max(0.1)) * n as f32).round() as i32).max(1);
            let height = h_cells(2.0).min(ni);
            apply_box(
                voxels,
                n,
                (frac(0.1), ni - depth, 0),
                (frac(0.9) - 1, ni - 1, height - 1),
                byte,
            )
        }
        LayoutPreset::Stage => {
            // Platform at the x- end: 25% of the width, full depth,
            // ~0.6 m high.
            let height = h_cells(0.6).min(ni);
            apply_box(
                voxels,
                n,
                (0, 0, 0),
                (frac(0.25) - 1, ni - 1, height - 1),
                byte,
            )
        }
    }
}

// ------------------------------------------------------------------
// Room presets
// ------------------------------------------------------------------

/// One-click room setup: dimensions + the six face materials.
/// Face order matches the app: [x-, x+, y-, y+, z-（床）, z+（天井）].
/// Material ids index `acoustic::material_presets()`:
/// 0 コンクリート, 1 ガラス, 2 木質パネル, 3 石膏ボード,
/// 4 カーペット, 5 吸音パネル50mm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoomPreset {
    pub name: &'static str,
    /// (width x, depth y, height z) in metres.
    pub dims: Vec3,
    pub face_materials: [usize; 6],
}

pub const ROOM_PRESETS: [RoomPreset; 5] = [
    RoomPreset {
        name: "教室",
        dims: [9.0, 7.0, 3.0],
        // 石膏ボード walls, ガラス on x+ (windows), 木質パネル floor.
        face_materials: [3, 1, 3, 3, 2, 3],
    },
    RoomPreset {
        name: "ホール",
        dims: [20.0, 15.0, 8.0],
        // 木質パネル everywhere.
        face_materials: [2, 2, 2, 2, 2, 2],
    },
    RoomPreset {
        name: "スタジオ",
        dims: [6.0, 5.0, 3.0],
        // 吸音パネル walls/ceiling, カーペット floor.
        face_materials: [5, 5, 5, 5, 4, 5],
    },
    RoomPreset {
        name: "リビング",
        dims: [5.0, 4.0, 2.6],
        // 石膏ボード walls, ガラス on x+, カーペット floor.
        face_materials: [3, 1, 3, 3, 4, 3],
    },
    RoomPreset {
        name: "会議室",
        dims: [8.0, 6.0, 3.0],
        // 石膏ボード walls, 吸音パネル on y+ (back), カーペット floor.
        face_materials: [3, 3, 3, 5, 4, 3],
    },
];

// ------------------------------------------------------------------
// Pressure planes + colormap
// ------------------------------------------------------------------

/// Pressure colormap shared with the slice display (WGSL + CPU):
/// red = positive, blue = negative, green = |p| * 0.35.
/// Returns RGBA bytes; alpha follows |p| so quiet areas of the 3D
/// pressure planes stay translucent.
pub fn pressure_rgba(p: f32, wall: bool) -> [u8; 4] {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
    if wall {
        return [b(0.35), b(0.35), b(0.38), 160];
    }
    [
        b(p * 1.6),
        b(p.abs() * 0.35),
        b(-p * 1.6),
        b(0.15 + p.abs() * 1.2),
    ]
}

/// The three pressure planes through the source, in draw order
/// XY (plan, z = source z), XZ (front, y = source y),
/// YZ (side, x = source x). Returns (plane, slice index) pairs.
pub fn pressure_planes(source_cell: (u32, u32, u32)) -> [(SlicePlane, u32); 3] {
    [
        (SlicePlane::Xy, source_cell.2),
        (SlicePlane::Xz, source_cell.1),
        (SlicePlane::Yz, source_cell.0),
    ]
}

/// Corners of a slice plane quad in room metres with UVs, in the
/// order (u0,v0), (u1,v0), (u1,v1), (u0,v1) where u/v are the
/// slice texture axes. The texture is stored row-major with v as
/// the row index (see acoustic::extract_slice and the slice
/// shader), so UV (0,0) is the (u=0, v=0) corner.
pub fn plane_quad(plane: SlicePlane, index: u32, n: u32, dims: Vec3) -> [(Vec3, [f32; 2]); 4] {
    let w = (index as f32 + 0.5) / n as f32;
    // (u, v) fraction -> room-metre point on the plane.
    let point = |u: f32, v: f32| -> Vec3 {
        match plane {
            SlicePlane::Xy => [u * dims[0], v * dims[1], w * dims[2]],
            SlicePlane::Xz => [u * dims[0], w * dims[1], v * dims[2]],
            SlicePlane::Yz => [w * dims[0], u * dims[1], v * dims[2]],
        }
    };
    [
        (point(0.0, 0.0), [0.0, 0.0]),
        (point(1.0, 0.0), [1.0, 0.0]),
        (point(1.0, 1.0), [1.0, 1.0]),
        (point(0.0, 1.0), [0.0, 1.0]),
    ]
}

/// Material display colour (RGB) for obstacle boxes in the 3D
/// view, by material id. Unknown ids fall back to grey.
pub fn material_color(material_id: u8) -> [u8; 3] {
    match material_id {
        0 => [150, 150, 155], // コンクリート
        1 => [140, 200, 230], // ガラス
        2 => [170, 125, 80],  // 木質パネル
        3 => [225, 220, 205], // 石膏ボード
        4 => [150, 70, 90],   // カーペット
        5 => [70, 70, 80],    // 吸音パネル50mm
        6 => [80, 190, 120],  // 完全吸収（開口）
        7 => [210, 215, 225], // 完全反射
        8 => [230, 150, 60],  // カスタム
        _ => [160, 160, 160],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn projector() -> Projector {
        Projector::new(
            Camera::default(),
            [6.0, 5.0, 3.0],
            [280.0, 0.0],
            [800.0, 600.0],
        )
    }

    #[test]
    fn room_centre_projects_to_view_centre() {
        let p = projector();
        let (s, _) = p.project([3.0, 2.5, 1.5]);
        assert!((s[0] - (280.0 + 400.0)).abs() < 0.01, "{s:?}");
        assert!((s[1] - 300.0).abs() < 0.01, "{s:?}");
    }

    #[test]
    fn known_point_projection_no_rotation() {
        // yaw = pitch = 0: screen x follows +x, screen y follows -z,
        // depth follows +y.
        let cam = Camera {
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
            pan: [0.0, 0.0],
        };
        let p = Projector::new(cam, [4.0, 4.0, 4.0], [0.0, 0.0], [400.0, 400.0]);
        let (centre, d0) = p.project([2.0, 2.0, 2.0]);
        let (right, _) = p.project([3.0, 2.0, 2.0]);
        let (up, _) = p.project([2.0, 2.0, 3.0]);
        let (_, d_far) = p.project([2.0, 3.0, 2.0]);
        assert!(right[0] > centre[0] && (right[1] - centre[1]).abs() < 0.01);
        assert!(up[1] < centre[1] && (up[0] - centre[0]).abs() < 0.01);
        assert!(d_far > d0);
        // 1 m in x moves exactly scale() points.
        assert!(((right[0] - centre[0]) - p.scale()).abs() < 0.01);
    }

    #[test]
    fn orbit_changes_projection_and_clamps() {
        let mut cam = Camera::default();
        let before = cam.rotate([1.0, 0.0, 0.0]);
        cam.orbit(100.0, 0.0);
        let after = cam.rotate([1.0, 0.0, 0.0]);
        assert!((before[0] - after[0]).abs() > 0.1);
        cam.orbit(0.0, 100_000.0);
        assert!(cam.pitch <= Camera::PITCH_LIMIT);
        cam.orbit(0.0, -200_000.0);
        assert!(cam.pitch >= -Camera::PITCH_LIMIT);
        cam.zoom_by(100.0);
        assert_eq!(cam.zoom, Camera::ZOOM_MAX);
        cam.zoom_by(0.0001);
        assert_eq!(cam.zoom, Camera::ZOOM_MIN);
    }

    #[test]
    fn rotate_unrotate_round_trip() {
        let cam = Camera {
            yaw: 0.7,
            pitch: -0.4,
            zoom: 2.0,
            pan: [10.0, -5.0],
        };
        let p = [1.3, -2.1, 0.9];
        let back = cam.unrotate(cam.rotate(p));
        for i in 0..3 {
            assert!((back[i] - p[i]).abs() < 1e-5, "{back:?} vs {p:?}");
        }
    }

    #[test]
    fn drag_unprojection_round_trip_horizontal_plane() {
        // Project a marker, then unproject its screen point onto
        // its own horizontal plane: must recover the marker.
        let p = projector();
        let marker = [1.2, 3.4, 1.1];
        let (screen, _) = p.project(marker);
        let hit = p
            .unproject_to_plane(screen, marker, [0.0, 0.0, 1.0])
            .expect("ray hits horizontal plane");
        for i in 0..3 {
            assert!((hit[i] - marker[i]).abs() < 1e-3, "{hit:?} vs {marker:?}");
        }
    }

    #[test]
    fn drag_unprojection_round_trip_vertical_plane() {
        let p = projector();
        let marker = [4.0, 1.0, 2.0];
        let (screen, _) = p.project(marker);
        // Vertical plane facing the camera (normal = horizontal
        // forward), as used for Shift+drag height movement.
        let fwd = p.camera.forward();
        let normal = [fwd[0], fwd[1], 0.0];
        let hit = p
            .unproject_to_plane(screen, marker, normal)
            .expect("ray hits vertical plane");
        for i in 0..3 {
            assert!((hit[i] - marker[i]).abs() < 1e-3, "{hit:?} vs {marker:?}");
        }
    }

    #[test]
    fn cell_metre_conversion_round_trip() {
        let dims = [6.0, 5.0, 3.0];
        let m = cell_centre_m((10.0, 20.0, 30.0), dims, 64);
        let back = metres_to_cell(m, dims, 64);
        assert!((back.0 - 10.0).abs() < 1e-4);
        assert!((back.1 - 20.0).abs() < 1e-4);
        assert!((back.2 - 30.0).abs() < 1e-4);
        // Out-of-room points clamp into the volume.
        let clamped = metres_to_cell([-5.0, 99.0, 1.5], dims, 64);
        assert_eq!(clamped.0, 0.0);
        assert_eq!(clamped.1, 63.0);
    }

    #[test]
    fn surface_voxel_extraction_known_map() {
        // 4^3 volume: one solid 2x2x2 block (material 2 -> byte 3)
        // plus one isolated voxel.
        let n = 4u32;
        let mut voxels = vec![0u8; 64];
        let idx = |x: usize, y: usize, z: usize| (z * 4 + y) * 4 + x;
        for z in 1..=2 {
            for y in 1..=2 {
                for x in 1..=2 {
                    voxels[idx(x, y, z)] = 3;
                }
            }
        }
        voxels[idx(0, 0, 0)] = 1;
        let (surface, capped) = surface_voxels(&voxels, n, MAX_DRAWN_BOXES);
        assert!(!capped);
        // Every block voxel touches air (2x2x2 has no interior).
        assert_eq!(surface.len(), 9);
        let isolated = surface.iter().find(|v| v.x == 0 && v.y == 0 && v.z == 0).unwrap();
        assert_eq!(isolated.material, 0);
        assert_eq!(isolated.exposed_faces, 0b11_1111);
        // A fully solid volume: only the outer shell is surface.
        let solid = vec![1u8; 64];
        let (shell, _) = surface_voxels(&solid, n, MAX_DRAWN_BOXES);
        assert_eq!(shell.len(), 64 - 8);
    }

    #[test]
    fn surface_voxel_cap_stride_sampling() {
        // Checkerboard-ish: many isolated voxels.
        let n = 16u32;
        let mut voxels = vec![0u8; (n * n * n) as usize];
        for z in (0..n).step_by(2) {
            for y in (0..n).step_by(2) {
                for x in (0..n).step_by(2) {
                    voxels[((z * n + y) * n + x) as usize] = 1;
                }
            }
        }
        let (all, capped) = surface_voxels(&voxels, n, usize::MAX);
        assert!(!capped);
        assert_eq!(all.len(), 512);
        let (sampled, capped) = surface_voxels(&voxels, n, 100);
        assert!(capped);
        assert!(sampled.len() <= 100, "{}", sampled.len());
        assert!(!sampled.is_empty());
    }

    #[test]
    fn box_edit_voxel_count() {
        let n = 16u32;
        let mut voxels = vec![0u8; (n * n * n) as usize];
        // 4 x 3 x 2 box = 24 voxels, corners in reverse order.
        let changed = apply_box(&mut voxels, n, (5, 6, 7), (2, 4, 6), 3);
        assert_eq!(changed, 24);
        assert_eq!(voxels.iter().filter(|&&v| v == 3).count(), 24);
        // Erasing the same box changes the same count back.
        let erased = apply_box(&mut voxels, n, (2, 4, 6), (5, 6, 7), 0);
        assert_eq!(erased, 24);
        // Out-of-range corners clamp instead of panicking.
        let clamped = apply_box(&mut voxels, n, (-10, -10, -10), (1, 1, 1), 1);
        assert_eq!(clamped, 8);
    }

    #[test]
    fn layout_presets_fill_within_bounds() {
        let n = 64u32;
        let dims = [6.0, 5.0, 3.0];
        for preset in LayoutPreset::ALL {
            let mut voxels = vec![0u8; (n * n * n) as usize];
            let changed = apply_layout_preset(&mut voxels, n, dims, preset, 4);
            if preset == LayoutPreset::Clear {
                assert_eq!(changed, 0);
            } else {
                assert!(changed > 0, "{preset:?}");
                // PartitionDoor also clears its doorway, so the
                // remaining filled count can be below `changed`.
                assert!(
                    voxels.iter().filter(|&&v| v == 4).count() <= changed,
                    "{preset:?}"
                );
            }
        }
        // Partition has a doorway: some air at floor level in the
        // partition plane, wall above the door.
        let mut voxels = vec![0u8; (n * n * n) as usize];
        apply_layout_preset(&mut voxels, n, dims, LayoutPreset::PartitionDoor, 4);
        let at = |x: u32, y: u32, z: u32| voxels[((z * n + y) * n + x) as usize];
        let y = n / 2;
        assert_eq!(at(n / 3, y, 0), 0, "doorway open at floor");
        assert_eq!(at(n / 3, y, n - 1), 4, "wall above doorway");
        assert_eq!(at(0, y, 0), 4, "partition reaches the side wall");
        // Clear removes obstacles but is a no-op on empty volume.
        let cleared = apply_layout_preset(&mut voxels, n, dims, LayoutPreset::Clear, 4);
        assert!(cleared > 0);
        assert!(voxels.iter().all(|&v| v == 0));
    }

    #[test]
    fn room_presets_are_valid() {
        let materials = crate::acoustic::material_presets();
        assert_eq!(ROOM_PRESETS.len(), 5);
        for preset in ROOM_PRESETS {
            for d in preset.dims {
                assert!((2.0..=30.0).contains(&d), "{} dim {d}", preset.name);
            }
            for f in preset.face_materials {
                assert!(f < materials.len(), "{} face material {f}", preset.name);
            }
        }
        // Spot-check the documented dimensions.
        assert_eq!(ROOM_PRESETS[0].dims, [9.0, 7.0, 3.0]); // 教室
        assert_eq!(ROOM_PRESETS[1].dims, [20.0, 15.0, 8.0]); // ホール
        assert_eq!(ROOM_PRESETS[3].dims, [5.0, 4.0, 2.6]); // リビング
    }

    #[test]
    fn pressure_plane_quad_uv_corners() {
        let dims = [6.0, 5.0, 3.0];
        // XY plane at z index 32/64: quad spans x/y fully at z=1.5ish.
        let quad = plane_quad(SlicePlane::Xy, 32, 64, dims);
        assert_eq!(quad[0].1, [0.0, 0.0]);
        assert_eq!(quad[2].1, [1.0, 1.0]);
        assert_eq!(quad[0].0[0], 0.0);
        assert_eq!(quad[0].0[1], 0.0);
        assert_eq!(quad[2].0[0], 6.0);
        assert_eq!(quad[2].0[1], 5.0);
        for (p, _) in quad {
            assert!((p[2] - 32.5 / 64.0 * 3.0).abs() < 1e-6);
        }
        // YZ plane: u = y, v = z, x fixed.
        let quad = plane_quad(SlicePlane::Yz, 0, 64, dims);
        assert_eq!(quad[1].0[1], 5.0); // u=1 -> y = depth
        assert_eq!(quad[2].0[2], 3.0); // v=1 -> z = height
        assert!((quad[0].0[0] - 0.5 / 64.0 * 6.0).abs() < 1e-6);
        // Planes through the source use its coordinates.
        let planes = pressure_planes((10, 20, 30));
        assert_eq!(planes[0], (SlicePlane::Xy, 30));
        assert_eq!(planes[1], (SlicePlane::Xz, 20));
        assert_eq!(planes[2], (SlicePlane::Yz, 10));
    }

    #[test]
    fn pressure_colormap_matches_slice_display() {
        // Same formula as acoustic3d_slice.wgsl / cpu render.
        assert_eq!(pressure_rgba(0.0, false)[0], 0);
        assert_eq!(pressure_rgba(0.0, false)[2], 0);
        assert!(pressure_rgba(0.5, false)[0] > 200); // red positive
        assert_eq!(pressure_rgba(0.5, false)[2], 0);
        assert!(pressure_rgba(-0.5, false)[2] > 200); // blue negative
        assert_eq!(pressure_rgba(0.0, true)[0], (0.35f32 * 255.0) as u8);
        // Quiet cells are more translucent than loud ones.
        assert!(pressure_rgba(0.0, false)[3] < pressure_rgba(0.5, false)[3]);
    }
}
