//! Tiny std-only file logger for startup diagnostics.
//!
//! Release builds use `windows_subsystem = "windows"`, so there is no
//! console to see a panic message on. Everything important during startup
//! (and every panic / wgpu uncaptured error) is appended to
//! `hybrid-sim-studio.log` — next to the exe when that directory is
//! writable, otherwise in the system temp directory. Each line is flushed
//! immediately so the last line before a crash is never lost in a buffer.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();
static WRITE_LOCK: Mutex<()> = Mutex::new(());

/// Resolve (once) and return the log file path.
pub fn init() -> &'static PathBuf {
    LOG_PATH.get_or_init(resolve_path)
}

/// The log file path (initialising the logger if needed).
pub fn path() -> PathBuf {
    init().clone()
}

fn resolve_path() -> PathBuf {
    const NAME: &str = "hybrid-sim-studio.log";
    // Preferred: next to the executable.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(NAME);
            if OpenOptions::new().create(true).append(true).open(&candidate).is_ok() {
                return candidate;
            }
        }
    }
    // Fallback: system temp directory.
    std::env::temp_dir().join(NAME)
}

fn timestamp() -> String {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => format!("{}.{:03}", d.as_secs(), d.subsec_millis()),
        Err(_) => "0.000".to_string(),
    }
}

/// Append one line to the log file and flush it. Never panics.
pub fn log(msg: &str) {
    let _guard = WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = init();
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "[{}] {}", timestamp(), msg);
        let _ = file.flush();
    }
}

/// Install a panic hook that appends the panic message + location to the
/// log file first, then runs the previous (default) hook.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            s.to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "Box<dyn Any>".to_string()
        };
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown location>".to_string());
        log(&format!("PANIC: {payload} at {location}"));
        previous(info);
    }));
}
