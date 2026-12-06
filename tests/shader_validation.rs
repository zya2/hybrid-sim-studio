//! CPU-only WGSL validation (parse + naga validate) for every shader.
//! This catches shader syntax/type errors without needing a GPU or a window.

fn validate(name: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: WGSL parse failed: {}", e.emit_to_string(source)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: validation failed: {e:?}"));
}

#[test]
fn all_shaders_validate() {
    validate("wave", include_str!("../src/shaders/wave.wgsl"));
    validate("acoustic", include_str!("../src/shaders/acoustic.wgsl"));
    validate("acoustic3d", include_str!("../src/shaders/acoustic3d.wgsl"));
    validate("acoustic3d_slice", include_str!("../src/shaders/acoustic3d_slice.wgsl"));
    validate("display", include_str!("../src/shaders/display.wgsl"));

    let common = include_str!("../src/shaders/fluid_common.wgsl");
    for (name, body) in [
        ("fluid_splat", include_str!("../src/shaders/fluid_splat.wgsl")),
        ("fluid_advect_vel", include_str!("../src/shaders/fluid_advect_vel.wgsl")),
        ("fluid_advect_dye", include_str!("../src/shaders/fluid_advect_dye.wgsl")),
        ("fluid_divergence", include_str!("../src/shaders/fluid_divergence.wgsl")),
        ("fluid_pressure", include_str!("../src/shaders/fluid_pressure.wgsl")),
        ("fluid_gradient", include_str!("../src/shaders/fluid_gradient.wgsl")),
        ("fluid_curl", include_str!("../src/shaders/fluid_curl.wgsl")),
        ("fluid_vorticity", include_str!("../src/shaders/fluid_vorticity.wgsl")),
        ("fluid_display", include_str!("../src/shaders/fluid_display.wgsl")),
        ("fluid_particles", include_str!("../src/shaders/fluid_particles.wgsl")),
        ("fluid_particle_draw", include_str!("../src/shaders/fluid_particle_draw.wgsl")),
    ] {
        validate(name, &format!("{common}\n{body}"));
    }
}
