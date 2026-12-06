// Shared params layout for all fluid shaders (each shader file includes
// this text by concatenation in fluid.rs, followed by its own bindings/main).
// One emitter (v0.7): pos_dir = (x, y, dir_x, dir_y),
// color = (r, g, b, dye_amount), misc = (radius, speed, period, duty),
// flags = (enabled 0/1, pulse mode 0/1, pad, pad).
struct Emitter {
    pos_dir: vec4<f32>,
    color: vec4<f32>,
    misc: vec4<f32>,
    flags: vec4<f32>,
};

struct Params {
    width: u32,
    height: u32,
    dt: f32,
    vel_dissipation: f32,
    dye_dissipation: f32,
    splat_x: f32,
    splat_y: f32,
    splat_dx: f32,
    splat_dy: f32,
    splat_radius: f32,
    splat_active: f32,
    splat_r: f32,
    splat_g: f32,
    splat_b: f32,
    vorticity_strength: f32,
    particle_count: u32,
    particle_lifetime: f32,
    particle_frame: u32,
    particle_color_mode: u32,
    _pad2: f32,
    emitter_sim_time: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
    emitters: array<Emitter, 4>,
};

fn cell_index(x: i32, y: i32, w: u32, h: u32) -> u32 {
    let cx = clamp(x, 0, i32(w) - 1);
    let cy = clamp(y, 0, i32(h) - 1);
    return u32(cy) * w + u32(cx);
}
