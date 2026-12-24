#[cfg(debug_assertions)]
mod imp {
    use std::fs::{self, File, OpenOptions};
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    const MAX_LOG_BYTES: u64 = 2 * 1024 * 1024;

    static START: OnceLock<Instant> = OnceLock::new();
    static LOG_FILE: Mutex<Option<File>> = Mutex::new(None);

    pub fn log_path() -> PathBuf {
        let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("velox").join("velox.log")
    }

    pub fn init() {
        let _ = START.get_or_init(Instant::now);
        let path = log_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let truncate = fs::metadata(&path).is_ok_and(|m| m.len() > MAX_LOG_BYTES);
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(truncate)
            .append(!truncate)
            .open(&path)
            .ok();

        if let Ok(mut guard) = LOG_FILE.lock() {
            *guard = file;
        }

        let epoch_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        write_line(
            "INFO",
            &format!(
                "=== Velox debug session started (unix={epoch_secs}, log={}) ===",
                path.display()
            ),
        );
    }

    pub fn write_line(level: &str, msg: &str) {
        let elapsed = START.get_or_init(Instant::now).elapsed().as_secs_f64();
        let line = format!("[+{elapsed:8.3}s] [{level:<5}] {msg}\n");
        let _ = std::io::stderr().write_all(line.as_bytes());
        if let Ok(mut guard) = LOG_FILE.lock()
            && let Some(ref mut file) = *guard
        {
            let _ = file.write_all(line.as_bytes());
            let _ = file.flush();
        }
    }
}

#[cfg(debug_assertions)]
pub use imp::{init, write_line};

#[cfg(not(debug_assertions))]
pub fn init() {}

#[macro_export]
macro_rules! debug_log {
    ($level:expr, $($arg:tt)*) => {{
        #[cfg(debug_assertions)]
        {
            $crate::logging::write_line($level, &format!($($arg)*));
        }
    }};
}
