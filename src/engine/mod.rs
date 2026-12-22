pub mod interpolator;
pub mod tensor;
pub mod upscaler;

pub use interpolator::RifeInterpolator;
pub use upscaler::UpscalerEngine;

use anyhow::{Result, anyhow};
use ort::environment::Environment;
use ort::session::{Session, builder::GraphOptimizationLevel};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

pub(crate) fn lock_mutex<'a, T>(mutex: &'a Mutex<T>, name: &str) -> Result<MutexGuard<'a, T>> {
    mutex
        .lock()
        .map_err(|_| anyhow!("{name} mutex poisoned after a worker panic"))
}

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

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn has_cuda_and_cudnn_runtime() -> bool {
    #[cfg(target_os = "windows")]
    {
        let mut dirs: Vec<std::path::PathBuf> = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default();
        if let Ok(exe) = std::env::current_exe()
            && let Some(parent) = exe.parent()
        {
            dirs.push(parent.to_path_buf());
        }
        let has_cudart = dirs.iter().any(|d| d.join("cudart64_13.dll").is_file());
        let has_cudnn = dirs.iter().any(|d| d.join("cudnn64_9.dll").is_file());
        has_cudart && has_cudnn
    }

    #[cfg(target_os = "linux")]
    {
        let mut dirs: Vec<std::path::PathBuf> = std::env::var_os("LD_LIBRARY_PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default();
        dirs.extend([
            std::path::PathBuf::from("/usr/local/cuda/lib64"),
            std::path::PathBuf::from("/usr/lib/x86_64-linux-gnu"),
            std::path::PathBuf::from("/usr/lib64"),
            std::path::PathBuf::from("/lib/x86_64-linux-gnu"),
        ]);
        let has_cudart = dirs.iter().any(|d| d.join("libcudart.so.13").exists());
        let has_cudnn = dirs.iter().any(|d| d.join("libcudnn.so.9").exists());
        has_cudart && has_cudnn
    }
}

pub fn execution_provider_label(nvidia_compute_cap: Option<(u32, u32)>) -> &'static str {
    #[cfg(target_os = "windows")]
    {
        if nvidia_compute_cap.is_some() && has_cuda_and_cudnn_runtime() {
            "CUDA"
        } else {
            "DirectML"
        }
    }
    #[cfg(target_os = "linux")]
    {
        if nvidia_compute_cap.is_some() && has_cuda_and_cudnn_runtime() {
            "CUDA"
        } else {
            "CPU"
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = nvidia_compute_cap;
        "CPU"
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn try_create_cuda_session(
    env: &Environment,
    path: &Path,
    nvidia_compute_cap: (u32, u32),
) -> Result<Session> {
    use ort::ep::CUDA;
    use ort::ep::cuda::{AttentionBackend, ConvAlgorithmSearch};

    let mut cuda = CUDA::default()
        .with_device_id(0)
        .with_prefer_nhwc(true)
        .with_fuse_conv_bias(true)
        .with_conv_max_workspace(true)
        .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic);

    if nvidia_compute_cap >= (8, 0) {
        cuda = cuda.with_tf32(true).with_attention_backend(
            AttentionBackend::FLASH_ATTENTION
                | AttentionBackend::CUDNN_FLASH_ATTENTION
                | AttentionBackend::EFFICIENT_ATTENTION,
        );
    }

    Session::builder(env)
        .map_err(|e| anyhow!("Failed to create ONNX session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("Failed to set optimization level: {e}"))?
        .with_execution_providers([cuda.build().error_on_failure()])
        .map_err(|e| anyhow!("CUDA execution provider unavailable: {e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow!("Failed to load ONNX model with CUDA from {}: {e}", path.display()))
}

pub fn create_ort_session(
    env: &Environment,
    path: &Path,
    nvidia_compute_cap: Option<(u32, u32)>,
) -> Result<Session> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if let Some(cc) = nvidia_compute_cap
        && has_cuda_and_cudnn_runtime()
        && let Ok(session) = try_create_cuda_session(env, path, cc)
    {
        return Ok(session);
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    let _ = nvidia_compute_cap;

    let builder = Session::builder(env)
        .map_err(|e| anyhow!("Failed to create ONNX session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("Failed to set optimization level: {e}"))?;

    #[cfg(target_os = "windows")]
    let mut builder = {
        use ort::ep::{DirectML, directml::PerformancePreference};
        // DirectML requires memory_pattern = false and sequential execution for optimal GPU scheduling
        builder
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("Failed to disable memory pattern: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("Failed to set sequential execution: {e}"))?
            .with_execution_providers([DirectML::default()
                .with_performance_preference(PerformancePreference::HighPerformance)
                .build()])
            .map_err(|e| anyhow!("Failed to register DirectML execution provider: {e}"))?
    };

    #[cfg(not(target_os = "windows"))]
    let mut builder = {
        use ort::ep::CPU;
        builder
            .with_execution_providers([CPU::default().build()])
            .map_err(|e| anyhow!("Failed to register CPU execution provider: {e}"))?
    };

    builder
        .commit_from_file(path)
        .map_err(|e| anyhow!("Failed to load ONNX model from {}: {e}", path.display()))
}
