pub mod image_pipe;
pub mod probe;
pub mod video_pipe;

use crate::config::{MediaKind, ProgressEvent, SystemCaps, UpscaleRequest};
use crate::engine::{RifeInterpolator, UpscalerEngine};
use crossbeam_channel::Sender;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub fn run_upscale_job(
    engine: Arc<UpscalerEngine>,
    rife: Arc<RifeInterpolator>,
    request: UpscaleRequest,
    caps: SystemCaps,
    progress_tx: Sender<ProgressEvent>,
    cancel: Arc<AtomicBool>,
) {
    let result = match request.media.kind {
        MediaKind::Image => image_pipe::upscale_image(&engine, &request, &progress_tx, &cancel),
        MediaKind::Video => {
            video_pipe::upscale_video(&engine, &rife, &request, &caps, &progress_tx, &cancel)
        }
    };

    match result {
        Ok((output_path, elapsed_secs, avg_fps)) => {
            let _ = progress_tx.send(ProgressEvent::Finished {
                output_path,
                elapsed_secs,
                avg_fps,
            });
        }
        Err(err) => {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = progress_tx.send(ProgressEvent::Cancelled);
            } else {
                let _ = progress_tx.send(ProgressEvent::Failed(format!("{err:#}")));
            }
        }
    }
}
