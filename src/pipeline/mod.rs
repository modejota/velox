pub mod image_pipe;
pub mod probe;
pub mod video_pipe;

use crate::config::{MediaKind, ProgressEvent, SystemCaps, UpscaleRequest};
use crate::engine::{RifeInterpolator, UpscalerEngine};
use crossbeam_channel::Sender;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub fn run_upscale_batch(
    engine: Arc<UpscalerEngine>,
    rife: Arc<RifeInterpolator>,
    requests: Vec<UpscaleRequest>,
    caps: SystemCaps,
    progress_tx: Sender<ProgressEvent>,
    cancel: Arc<AtomicBool>,
) {
    let total = requests.len();
    if total == 0 {
        return;
    }

    let batch_start = Instant::now();
    let mut last_output = None;
    let mut last_avg_fps = None;
    let mut completed = 0usize;

    for (idx, request) in requests.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let _ = progress_tx.send(ProgressEvent::Cancelled);
            return;
        }

        if total > 1 {
            let _ = progress_tx.send(ProgressEvent::BatchItemStarted {
                index: idx + 1,
                total,
                filename: request.media.filename().into_owned(),
            });
        }

        let result = match request.media.kind {
            MediaKind::Image => {
                image_pipe::upscale_image(&engine, &request, &caps, &progress_tx, &cancel)
            }
            MediaKind::Video => {
                video_pipe::upscale_video(&engine, &rife, &request, &caps, &progress_tx, &cancel)
            }
        };

        match result {
            Ok((output_path, _elapsed, avg_fps)) => {
                last_output = Some(output_path);
                last_avg_fps = avg_fps;
                completed += 1;
            }
            Err(err) => {
                if cancel.load(Ordering::Relaxed) {
                    crate::debug_log!("INFO", "Upscale job cancelled");
                    let _ = progress_tx.send(ProgressEvent::Cancelled);
                } else {
                    crate::debug_log!("ERROR", "Upscale job failed: {err:#}");
                    let _ = progress_tx.send(ProgressEvent::Failed(format!("{err:#}")));
                }
                return;
            }
        }
    }

    if let Some(output_path) = last_output {
        let _ = progress_tx.send(ProgressEvent::Finished {
            output_path,
            elapsed_secs: batch_start.elapsed().as_secs_f64(),
            avg_fps: if total == 1 { last_avg_fps } else { None },
            completed_count: completed,
        });
    }
}
