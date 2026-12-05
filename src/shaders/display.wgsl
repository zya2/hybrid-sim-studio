struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct ViewParams {
    panel_px: f32,
    window_w: f32,
    window_h: f32,
    _pad: f32,
};

@group(0) @binding(0) var sim_tex: texture_2d<f32>;
@group(0) @binding(1) var sim_sampler: sampler;
@group(0) @binding(2) var<uniform> view: ViewParams;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Fullscreen triangle.
    var out: VsOut;
    let x = f32(i32(vi << 1u) & 2) * 2.0 - 1.0;
    let y = f32(i32(vi) & 2) * 2.0 - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, 1.0 - (y + 1.0) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Simulation viewport = window area right of the egui panel.
    let frag_px = in.uv * vec2<f32>(view.window_w, view.window_h);
    if (frag_px.x < view.panel_px) {
        return vec4<f32>(0.08, 0.08, 0.09, 1.0);
    }
    let sim_uv = vec2<f32>(
        (frag_px.x - view.panel_px) / max(view.window_w - view.panel_px, 1.0),
        frag_px.y / max(view.window_h, 1.0),
    );
    return textureSample(sim_tex, sim_sampler, sim_uv);
}
