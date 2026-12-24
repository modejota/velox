pub mod fp32;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionProvider {
    #[cfg_attr(not(any(target_os = "windows", target_os = "linux")), allow(dead_code))]
    Cuda,
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    DirectMl,
    #[cfg_attr(target_os = "windows", allow(dead_code))]
    Cpu,
}

impl ExecutionProvider {
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::DirectMl => "DirectML",
            Self::Cpu => "CPU",
        }
    }
}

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
fn cuda_runtime_search_dirs() -> Vec<std::path::PathBuf> {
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
        dirs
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
        dirs
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn has_cuda_and_cudnn_runtime() -> bool {
    let dirs = cuda_runtime_search_dirs();
    #[cfg(target_os = "windows")]
    let (cudart_name, cudnn_name) = ("cudart64_13.dll", "cudnn64_9.dll");
    #[cfg(target_os = "linux")]
    let (cudart_name, cudnn_name) = ("libcudart.so.13", "libcudnn.so.9");

    let has_cudart = dirs.iter().any(|d| d.join(cudart_name).is_file());
    let has_cudnn = dirs.iter().any(|d| d.join(cudnn_name).is_file());
    has_cudart && has_cudnn
}

#[cfg(all(debug_assertions, target_os = "windows"))]
fn log_missing_cuda_runtime_hint() {
    let dirs = cuda_runtime_search_dirs();
    let has_cudart = dirs.iter().any(|d| d.join("cudart64_13.dll").is_file());
    let has_cudnn = dirs.iter().any(|d| d.join("cudnn64_9.dll").is_file());

    crate::debug_log!(
        "WARN",
        "CUDA runtime not on PATH/exe dir (cudart64_13.dll={}, cudnn64_9.dll={}); falling back to DirectML",
        has_cudart,
        has_cudnn
    );

    if !has_cudart
        && let Ok(entries) =
            std::fs::read_dir(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    {
        for entry in entries.flatten() {
            let candidate = entry.path().join("bin").join("x64");
            if candidate.join("cudart64_13.dll").is_file() {
                crate::debug_log!(
                    "WARN",
                    "Found cudart64_13.dll outside PATH at: {} (add this folder to PATH to enable CUDA)",
                    candidate.display()
                );
                break;
            }
        }
    }

    if !has_cudnn
        && let Ok(entries) = std::fs::read_dir(r"C:\Program Files\NVIDIA\CUDNN")
    {
        'outer: for ver in entries.flatten() {
            let bin = ver.path().join("bin");
            if let Ok(cuda_vers) = std::fs::read_dir(&bin) {
                for cuda_ver in cuda_vers.flatten() {
                    let name = cuda_ver.file_name();
                    if name.to_string_lossy().starts_with("13.") {
                        let candidate = cuda_ver.path().join("x64");
                        if candidate.join("cudnn64_9.dll").is_file() {
                            crate::debug_log!(
                                "WARN",
                                "Found cudnn64_9.dll outside PATH at: {} (add this folder to PATH to enable CUDA)",
                                candidate.display()
                            );
                            break 'outer;
                        }
                    }
                }
            }
        }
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
    model: Option<&[u8]>,
    nvidia_compute_cap: (u32, u32),
) -> Result<Session> {
    use ort::ep::CUDA;
    use ort::ep::cuda::{AttentionBackend, ConvAlgorithmSearch};

    let mut cuda = CUDA::default()
        .with_device_id(0)
        // Disable NHWC layout rewriting: ORT's NHWC transformer corrupts symbolic output shapes
        // on 4x super-resolution models (e.g. DAT/HAT PixelShuffle -> conv_last), causing
        // "Shape mismatch attempting to re-use buffer" crashes at runtime.
        .with_prefer_nhwc(false)
        // Keep bias fusion off: the fused Conv path fails in cuDNN ("HEURISTIC_QUERY_FAILED") or
        // silently returns noise (CUDA 13.5 + cuDNN 9.29, RTX 5080).
        .with_fuse_conv_bias(false)
        .with_conv_max_workspace(false)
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
        // Exported super-resolution ONNX models (e.g. DAT/HAT/custom Spandrel exports) often
        // reuse the same symbolic `dim_param` names for 1x input and 4x output, which causes
        // ORT's static memory-pattern planner to fail with buffer-reuse shape mismatches.
        // CUDA's BFC arena still pools GPU memory dynamically with memory_pattern disabled.
        .with_memory_pattern(false)
        .map_err(|e| anyhow!("Failed to disable memory pattern: {e}"))?
        .with_execution_providers([cuda.build().error_on_failure()])
        .map_err(|e| anyhow!("CUDA execution provider unavailable: {e}"))?
        .commit(path, model)
        .map_err(|e| anyhow!("Failed to load ONNX model with CUDA from {}: {e}", path.display()))
}

/// Loads from `model` bytes when given (e.g. a converted copy of `path`), else from `path`.
trait CommitModel {
    fn commit(self, path: &Path, model: Option<&[u8]>) -> ort::Result<Session>;
}

impl CommitModel for ort::session::builder::SessionBuilder {
    fn commit(mut self, path: &Path, model: Option<&[u8]>) -> ort::Result<Session> {
        match model {
            Some(bytes) => self.commit_from_memory(bytes),
            None => self.commit_from_file(path),
        }
    }
}

pub fn create_ort_session(
    env: &Environment,
    path: &Path,
    nvidia_compute_cap: Option<(u32, u32)>,
    model: Option<&[u8]>,
) -> Result<(Session, ExecutionProvider)> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if let Some(cc) = nvidia_compute_cap {
        if has_cuda_and_cudnn_runtime() {
            match try_create_cuda_session(env, path, model, cc) {
                Ok(session) => {
                    crate::debug_log!(
                        "INFO",
                        "Loaded {} with CUDA (compute cap {}.{})",
                        path.display(),
                        cc.0,
                        cc.1
                    );
                    return Ok((session, ExecutionProvider::Cuda));
                }
                Err(_err) => {
                    crate::debug_log!(
                        "WARN",
                        "CUDA session init failed for {} (falling back): {_err:#}",
                        path.display()
                    );
                }
            }
        } else {
            #[cfg(all(debug_assertions, target_os = "windows"))]
            log_missing_cuda_runtime_hint();
            #[cfg(all(debug_assertions, target_os = "linux"))]
            crate::debug_log!(
                "WARN",
                "CUDA runtime libraries (libcudart.so.13 / libcudnn.so.9) not found; falling back to CPU"
            );
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    let _ = nvidia_compute_cap;

    let builder = Session::builder(env)
        .map_err(|e| anyhow!("Failed to create ONNX session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("Failed to set optimization level: {e}"))?;

    #[cfg(target_os = "windows")]
    let (builder, provider) = {
        use ort::ep::{DirectML, directml::PerformancePreference};
        // DirectML requires memory_pattern = false and sequential execution for optimal GPU scheduling
        let b = builder
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("Failed to disable memory pattern: {e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("Failed to set sequential execution: {e}"))?
            .with_execution_providers([DirectML::default()
                .with_performance_preference(PerformancePreference::HighPerformance)
                .build()])
            .map_err(|e| anyhow!("Failed to register DirectML execution provider: {e}"))?;
        (b, ExecutionProvider::DirectMl)
    };

    #[cfg(not(target_os = "windows"))]
    let (builder, provider) = {
        use ort::ep::CPU;
        let b = builder
            .with_execution_providers([CPU::default().build()])
            .map_err(|e| anyhow!("Failed to register CPU execution provider: {e}"))?;
        (b, ExecutionProvider::Cpu)
    };

    let session = builder
        .commit(path, model)
        .map_err(|e| anyhow!("Failed to load ONNX model from {}: {e}", path.display()))?;
    crate::debug_log!(
        "INFO",
        "Loaded {} with {}",
        path.display(),
        provider.label()
    );
    Ok((session, provider))
}
