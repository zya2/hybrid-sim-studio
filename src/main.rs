#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod acoustic;
mod app;
mod cpu;
mod export;
mod log;
mod fluid;
mod gpu;
mod project;
mod view3d;
mod wave;

fn main() {
    app::run();
}
