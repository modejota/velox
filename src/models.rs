use crate::config::{ModelPreset, ModelSelection, ProgressEvent};
use anyhow::{Context, Result};
use crossbeam_channel::Sender;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

const MIN_VALID_MODEL_BYTES: u64 = 100_000;
const DOWNLOAD_CHUNK_BYTES: usize = 256 * 1024;

pub const RIFE_MODEL_FILENAME: &str = "rife_v4.25_v2.onnx";
pub const RIFE_MODEL_URL: &str =
    "https://huggingface.co/notaneimu/onnx-image-models/resolve/main/rife_v4.25_v2.onnx";

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub fn models_dir() -> PathBuf {
    let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("velox").join("models")
}

pub fn model_path(preset: ModelPreset) -> PathBuf {
    models_dir().join(preset.filename())
}

pub fn rife_model_path() -> PathBuf {
    models_dir().join(RIFE_MODEL_FILENAME)
}

pub fn is_model_cached(selection: &ModelSelection) -> bool {
    match selection {
        ModelSelection::Preset(preset) => {
            fs::metadata(model_path(*preset)).is_ok_and(|m| m.len() > MIN_VALID_MODEL_BYTES)
        }
        ModelSelection::Custom(path) => {
            fs::metadata(path).is_ok_and(|m| m.len() > MIN_VALID_MODEL_BYTES)
        }
    }
}

/// Scans `%LOCALAPPDATA%\velox\models` for any user-supplied `.onnx` models not in the built-in list.
pub fn discover_custom_models() -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(models_dir()) else {
        return Vec::new();
    };
    let mut custom = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref()
            != Some("onnx")
        {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_builtin = fname == RIFE_MODEL_FILENAME
            || ModelPreset::ALL.iter().any(|p| p.filename() == fname);
        if !is_builtin && fs::metadata(&path).is_ok_and(|m| m.len() > MIN_VALID_MODEL_BYTES) {
            custom.push(path);
        }
    }
    custom.sort();
    custom
}

/// Copies a dropped `.onnx` file into `%LOCALAPPDATA%\velox\models` and returns its installed path.
pub fn install_custom_model(source: &Path) -> Result<PathBuf> {
    let fname = source
        .file_name()
        .context("Invalid ONNX file path")?;
    let dir = models_dir();
    fs::create_dir_all(&dir).context("Failed to create models directory")?;
    let dest = dir.join(fname);
    if source != dest {
        fs::copy(source, &dest).with_context(|| {
            format!(
                "Failed to copy custom model {} into {}",
                source.display(),
                dest.display()
            )
        })?;
    }
    Ok(dest)
}

/// Ensures the requested model (built-in preset or local custom ONNX) exists and returns its path.
pub fn resolve_model_path(
    selection: &ModelSelection,
    progress_tx: Option<&Sender<ProgressEvent>>,
    cancel: &AtomicBool,
) -> Result<PathBuf> {
    match selection {
        ModelSelection::Preset(preset) => ensure_model(*preset, progress_tx, cancel),
        ModelSelection::Custom(path) => {
            if fs::metadata(path).is_ok_and(|m| m.len() > MIN_VALID_MODEL_BYTES) {
                Ok(path.clone())
            } else {
                anyhow::bail!("Custom ONNX model not found: {}", path.display())
            }
        }
    }
}

/// Returns `(cached_file_count, total_bytes)` for all `.onnx` models in the local cache directory.
pub fn cached_models_summary() -> (usize, u64) {
    let Ok(entries) = fs::read_dir(models_dir()) else {
        return (0, 0);
    };
    let mut count = 0usize;
    let mut bytes = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("onnx")
            && let Ok(meta) = entry.metadata()
            && meta.len() > MIN_VALID_MODEL_BYTES
        {
            count += 1;
            bytes += meta.len();
        }
    }
    (count, bytes)
}

/// Ensures the requested upscaling/restoration ONNX model exists locally.
pub fn ensure_model(
    preset: ModelPreset,
    progress_tx: Option<&Sender<ProgressEvent>>,
    cancel: &AtomicBool,
) -> Result<PathBuf> {
    let path = model_path(preset);
    ensure_downloaded_file(
        &path,
        preset.download_url(),
        preset.label(),
        progress_tx,
        cancel,
    )?;
    Ok(path)
}

/// Ensures the RIFE v4.25 frame interpolation ONNX model exists locally.
pub fn ensure_rife_model(
    progress_tx: Option<&Sender<ProgressEvent>>,
    cancel: &AtomicBool,
) -> Result<PathBuf> {
    let path = rife_model_path();
    ensure_downloaded_file(
        &path,
        RIFE_MODEL_URL,
        "RIFE v4.25",
        progress_tx,
        cancel,
    )?;
    Ok(path)
}

fn ensure_downloaded_file(
    path: &Path,
    url: &str,
    display_name: &str,
    progress_tx: Option<&Sender<ProgressEvent>>,
    cancel: &AtomicBool,
) -> Result<()> {
    if fs::metadata(path).is_ok_and(|m| m.len() > MIN_VALID_MODEL_BYTES) {
        return Ok(());
    }

    let dir = models_dir();
    fs::create_dir_all(&dir).context("Failed to create models directory")?;

    if let Some(tx) = progress_tx {
        let _ = tx.send(ProgressEvent::Status(format!(
            "Downloading {display_name}..."
        )));
    }

    let tmp_path = path.with_extension("onnx.part");
    let mut guard = TempFileGuard::new(tmp_path.clone());

    let response = ureq::get(url)
        .call()
        .with_context(|| format!("Failed to download model from {url}"))?;

    let total = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    let mut reader = response.into_body().into_reader();
    let mut file = File::create(&tmp_path).context("Failed to create temporary model file")?;
    let mut buf = vec![0u8; DOWNLOAD_CHUNK_BYTES];
    let mut downloaded: u64 = 0;

    loop {
        if cancel.load(Ordering::Relaxed) {
            anyhow::bail!("Model download cancelled");
        }
        let n = reader.read(&mut buf).context("Error reading model stream")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .context("Error writing model file")?;
        downloaded += n as u64;
        if let Some(tx) = progress_tx {
            let _ = tx.send(ProgressEvent::ModelDownload { downloaded, total });
        }
    }

    file.flush()?;
    drop(file);

    // On Windows, `fs::rename` fails if the destination already exists (e.g. a corrupt stub).
    let _ = fs::remove_file(path);
    fs::rename(&tmp_path, path).context("Failed to finalize downloaded model")?;
    guard.disarm();

    Ok(())
}
