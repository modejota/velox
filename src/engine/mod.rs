pub mod interpolator;
pub mod tensor;
pub mod upscaler;

pub use interpolator::RifeInterpolator;
pub use upscaler::UpscalerEngine;

use anyhow::{Result, anyhow};
use ort::environment::Environment;
use std::sync::Mutex;

static ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

/// Returns the single process-wide ONNX Runtime `Environment`, initializing it once on demand.
pub fn shared_ort_env() -> Result<Environment> {
    let mut guard = ORT_ENV
        .lock()
        .map_err(|_| anyhow!("ONNX Runtime environment mutex poisoned"))?;
    if let Some(ref env) = *guard {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("velox")
        .build()
        .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
    *guard = Some(env.clone());
    Ok(env)
}
