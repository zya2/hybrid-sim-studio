#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod acoustic;
mod app;
mod cpu;
mod log;
mod fluid;
mod gpu;
mod wave;

fn main() {
    app::run();
}
