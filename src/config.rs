use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
}

impl MediaKind {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" => Some(Self::Image),
            "mp4" | "mkv" | "mov" | "webm" | "avi" | "m4v" | "flv" | "wmv" | "ts" => {
                Some(Self::Video)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CustomAxis {
    Width,
    #[default]
    Height,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomResolution {
    pub axis: CustomAxis,
    pub value: u32,
}

impl Default for CustomResolution {
    fn default() -> Self {
        Self {
            axis: CustomAxis::Height,
            value: 2160,
        }
    }
}

impl CustomResolution {
    pub const MIN_PX: u32 = 64;
    pub const MAX_PX: u32 = 32_768;

    pub fn clamped_value(self) -> u32 {
        self.value.clamp(Self::MIN_PX, Self::MAX_PX)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetResolution {
    Scale1x,
    Scale2x,
    Scale4x,
    P1080,
    P1440,
    P4K,
    Custom,
}

impl TargetResolution {
    pub const ALL: [Self; 7] = [
        Self::Scale1x,
        Self::Scale2x,
        Self::Scale4x,
        Self::P1080,
        Self::P1440,
        Self::P4K,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Scale1x => "1×",
            Self::Scale2x => "2×",
            Self::Scale4x => "4×",
            Self::P1080 => "1080p",
            Self::P1440 => "1440p",
            Self::P4K => "4K",
            Self::Custom => "Custom",
        }
    }

    pub fn file_suffix(self, out_w: u32, out_h: u32) -> Cow<'static, str> {
        match self {
            Self::Scale1x => Cow::Borrowed("1x"),
            Self::Scale2x => Cow::Borrowed("2x"),
            Self::Scale4x => Cow::Borrowed("4x"),
            Self::P1080 => Cow::Borrowed("1080p"),
            Self::P1440 => Cow::Borrowed("1440p"),
            Self::P4K => Cow::Borrowed("4K"),
            Self::Custom => Cow::Owned(format!("{out_w}x{out_h}")),
        }
    }

    /// Computes exact output dimensions preserving aspect ratio.
    /// For video, ensures both width and height are even (required by YUV420p/NVENC).
    pub fn compute_dims(
        self,
        src_w: u32,
        src_h: u32,
        is_video: bool,
        custom: CustomResolution,
    ) -> (u32, u32) {
        let (mut w, mut h) = match self {
            Self::Scale1x => (src_w, src_h),
            Self::Scale2x => (src_w.saturating_mul(2), src_h.saturating_mul(2)),
            Self::Scale4x => (src_w.saturating_mul(4), src_h.saturating_mul(4)),
            Self::P1080 => fit_short_side(src_w, src_h, 1080),
            Self::P1440 => fit_short_side(src_w, src_h, 1440),
            Self::P4K => fit_short_side(src_w, src_h, 2160),
            Self::Custom => fit_custom_axis(src_w, src_h, custom),
        };
        if is_video {
            w = w.next_multiple_of(2);
            h = h.next_multiple_of(2);
        }
        (w.max(2), h.max(2))
    }
}

fn fit_custom_axis(src_w: u32, src_h: u32, custom: CustomResolution) -> (u32, u32) {
    let val = custom.clamped_value();
    if src_w == 0 || src_h == 0 {
        return (val, val);
    }
    match custom.axis {
        CustomAxis::Width => {
            let scale = f64::from(val) / f64::from(src_w);
            (val, (f64::from(src_h) * scale).round() as u32)
        }
        CustomAxis::Height => {
            let scale = f64::from(val) / f64::from(src_h);
            ((f64::from(src_w) * scale).round() as u32, val)
        }
    }
}

fn fit_short_side(src_w: u32, src_h: u32, target_short_side: u32) -> (u32, u32) {
    if src_w == 0 || src_h == 0 {
        return (target_short_side, target_short_side);
    }
    if src_w >= src_h {
        let scale = f64::from(target_short_side) / f64::from(src_h);
        ((f64::from(src_w) * scale).round() as u32, target_short_side)
    } else {
        let scale = f64::from(target_short_side) / f64::from(src_w);
        (target_short_side, (f64::from(src_h) * scale).round() as u32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageFormat {
    Png,
    WebP,
    Jpeg,
}

impl ImageFormat {
    pub const ALL: [Self; 3] = [Self::Png, Self::WebP, Self::Jpeg];

    pub fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::WebP => "WebP",
            Self::Jpeg => "JPEG",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::WebP => "webp",
            Self::Jpeg => "jpg",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoCodec {
    H264,
    H265,
    Av1,
}

impl VideoCodec {
    pub const ALL: [Self; 3] = [Self::H264, Self::H265, Self::Av1];

    pub fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::H265 => "H.265",
            Self::Av1 => "AV1",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            Self::H264 | Self::H265 | Self::Av1 => "mp4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetFps {
    Original,
    Fps60,
    Double,
}

impl TargetFps {
    pub const ALL: [Self; 3] = [Self::Original, Self::Fps60, Self::Double];

    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "ORIG",
            Self::Fps60 => "60 FPS",
            Self::Double => "2× FPS",
        }
    }

    /// Resolves the target output framerate given the source video's FPS.
    /// Returns `None` when no interpolation is needed.
    pub fn resolve_output_fps(self, src_fps: f64) -> Option<f64> {
        match self {
            Self::Original => None,
            Self::Fps60 => {
                if src_fps >= 59.5 {
                    None
                } else {
                    Some(60.0)
                }
            }
            Self::Double => Some((src_fps * 2.0).min(120.0)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceIntensity {
    Light,
    Balanced,
    Heavy,
}

impl ResourceIntensity {
    pub fn label(self) -> &'static str {
        match self {
            Self::Light => "LIGHT",
            Self::Balanced => "BALANCED",
            Self::Heavy => "HEAVY",
        }
    }

    pub fn vram_hint(self) -> &'static str {
        match self {
            Self::Light => "Low VRAM · Real-time video",
            Self::Balanced => "Medium VRAM · Crisp detail",
            Self::Heavy => "High VRAM · Transformer quality",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelPreset {
    /// RealESR-General-x4v3 (SRVGGNetCompact FP16) — ~2.3 MB, fastest real-time speed
    FastV3,
    /// 4x-UltraSharp V2 (FP32) — natural textures & mild artifact cleanup
    UltraSharpV2,
    /// 4xNomos8kDAT (Dual Aggregation Transformer, FP32) — strong denoise + compression restore
    NomosDat,
    /// 4xNomos8kSCHAT-L (Hybrid Attention Transformer Large, FP32) — heavyweight flagship restore
    NomosHatL,
    /// RealESRGAN-x4plus (RRDBNet FP16) — classic sharp photographic upscale
    UltraX4,
    /// RealESR-Anime-x4 (FP16) — crisp line-art & animation
    AnimeX4,
    /// SCUNet-GAN (Swin-Conv-UNet, 1x FP32) — dedicated blind denoiser & artifact remover
    ScuNetDenoise,
}

impl ModelPreset {
    pub const ALL: [Self; 7] = [
        Self::FastV3,
        Self::UltraSharpV2,
        Self::NomosDat,
        Self::NomosHatL,
        Self::UltraX4,
        Self::AnimeX4,
        Self::ScuNetDenoise,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::FastV3 => "Turbo v3",
            Self::UltraSharpV2 => "UltraSharp v2",
            Self::NomosDat => "Nomos DAT",
            Self::NomosHatL => "Nomos HAT-L",
            Self::UltraX4 => "RealESRGAN x4+",
            Self::AnimeX4 => "Anime x4",
            Self::ScuNetDenoise => "SCUNet Denoise",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::FastV3 => "FAST · 4×",
            Self::UltraSharpV2 => "SHARP · 4×",
            Self::NomosDat => "RESTORE · 4×",
            Self::NomosHatL => "ULTRA · 4×",
            Self::UltraX4 => "CLASSIC · 4×",
            Self::AnimeX4 => "ANIME · 4×",
            Self::ScuNetDenoise => "DENOISE · 1×",
        }
    }

    pub fn intensity(self) -> ResourceIntensity {
        match self {
            Self::FastV3 => ResourceIntensity::Light,
            Self::UltraSharpV2 | Self::UltraX4 | Self::AnimeX4 => ResourceIntensity::Balanced,
            Self::NomosDat | Self::NomosHatL | Self::ScuNetDenoise => ResourceIntensity::Heavy,
        }
    }

    pub fn approx_size_mb(self) -> f32 {
        match self {
            Self::FastV3 => 2.3,
            Self::UltraX4 | Self::AnimeX4 => 33.0,
            Self::UltraSharpV2 => 51.8,
            Self::NomosDat => 89.9,
            Self::ScuNetDenoise => 91.3,
            Self::NomosHatL => 162.0,
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::FastV3 => "Compact FP16 CNN. Ideal for high-FPS video and instant previews.",
            Self::UltraSharpV2 => "Natural texture upscale with light noise & artifact cleanup.",
            Self::NomosDat => "Dual Aggregation Transformer. Strong H.264/JPEG restoration.",
            Self::NomosHatL => "Flagship Hybrid Attention Transformer. Maximum detail, slowest.",
            Self::UltraX4 => "Classic RRDBNet FP16 photographic 4× super-resolution.",
            Self::AnimeX4 => "Tuned for crisp line-art, cel shading, and 2D animation.",
            Self::ScuNetDenoise => "1× Swin-Conv-UNet blind denoiser & compression cleaner.",
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::FastV3 => "RealESR_Gx4_fp16.onnx",
            Self::UltraSharpV2 => "4x-UltraSharpV2_fp32_op17.onnx",
            Self::NomosDat => "4xNomos8kDAT.onnx",
            Self::NomosHatL => "4xNomos8kSCHAT-L.onnx",
            Self::UltraX4 => "RealESRGANx4_fp16.onnx",
            Self::AnimeX4 => "RealESR_Animex4_fp16.onnx",
            Self::ScuNetDenoise => "SCUNet-GAN.onnx",
        }
    }

    pub fn download_url(self) -> &'static str {
        match self {
            Self::FastV3 => {
                "https://huggingface.co/FuryTMP/RealESR_Gx4_fp16/resolve/main/RealESR_Gx4_fp16.onnx"
            }
            Self::UltraSharpV2 => {
                "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4x-UltraSharpV2_fp32_op17.onnx"
            }
            Self::NomosDat => {
                "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xNomos8kDAT.onnx"
            }
            Self::NomosHatL => {
                "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xNomos8kSCHAT-L.onnx"
            }
            Self::UltraX4 => {
                "https://huggingface.co/FuryTMP/RealESRGANx4_fp16/resolve/main/RealESRGANx4_fp16.onnx"
            }
            Self::AnimeX4 => {
                "https://huggingface.co/FuryTMP/RealESR_Animex4_fp16/resolve/main/RealESR_Animex4_fp16.onnx"
            }
            Self::ScuNetDenoise => {
                "https://huggingface.co/deepghs/image_restoration/resolve/main/SCUNet-GAN.onnx"
            }
        }
    }

    pub fn native_scale(self) -> usize {
        match self {
            Self::ScuNetDenoise => 1,
            _ => 4,
        }
    }

    /// Short filename-safe slug used in non-destructive output filenames.
    pub fn file_slug(self) -> &'static str {
        match self {
            Self::FastV3 => "turbo",
            Self::UltraSharpV2 => "ultrasharp",
            Self::NomosDat => "dat",
            Self::NomosHatL => "hat",
            Self::UltraX4 => "realesrgan",
            Self::AnimeX4 => "anime",
            Self::ScuNetDenoise => "denoise",
        }
    }

    /// Heavier Transformer models need smaller tiles in FP32 to avoid VRAM spikes.
    pub fn is_heavy_transformer(self) -> bool {
        matches!(
            self,
            Self::UltraSharpV2 | Self::NomosDat | Self::NomosHatL | Self::ScuNetDenoise
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TileSizeOption {
    #[default]
    Auto,
    Px256,
    Px512,
}

impl TileSizeOption {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Px256, Self::Px512];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Px256 => "256",
            Self::Px512 => "512",
        }
    }

    pub fn max_tile_px(self, is_heavy_transformer: bool, vram_tier: VramTier) -> usize {
        match self {
            Self::Auto => vram_tier.auto_max_tile_px(is_heavy_transformer),
            Self::Px256 => 256,
            Self::Px512 => 512,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum QualityPreset {
    High,
    #[default]
    Balanced,
    Compact,
}

impl QualityPreset {
    pub const ALL: [Self; 3] = [Self::High, Self::Balanced, Self::Compact];

    pub fn label(self) -> &'static str {
        match self {
            Self::High => "HIGH",
            Self::Balanced => "BALANCED",
            Self::Compact => "SMALL",
        }
    }

    pub fn jpeg_quality(self) -> u8 {
        match self {
            Self::High => 98,
            Self::Balanced => 93,
            Self::Compact => 84,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AudioMode {
    #[default]
    Copy,
    Mute,
}

impl AudioMode {
    pub const ALL: [Self; 2] = [Self::Copy, Self::Mute];

    pub fn label(self) -> &'static str {
        match self {
            Self::Copy => "COPY",
            Self::Mute => "MUTE",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdvancedOptions {
    pub tile_size: TileSizeOption,
    pub quality: QualityPreset,
    pub audio: AudioMode,
    pub output_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ThemeMode {
    #[default]
    Paper,
    Obsidian,
}

impl ThemeMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Paper => Self::Obsidian,
            Self::Obsidian => Self::Paper,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Paper => "PAPER",
            Self::Obsidian => "DARK",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelSelection {
    Preset(ModelPreset),
    Custom(PathBuf),
}

impl Default for ModelSelection {
    fn default() -> Self {
        Self::Preset(ModelPreset::FastV3)
    }
}

impl ModelSelection {
    pub fn display_label(&self) -> String {
        match self {
            Self::Preset(p) => p.label().to_ascii_uppercase(),
            Self::Custom(path) => path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("CUSTOM")
                .to_ascii_uppercase(),
        }
    }

    pub fn tag(&self) -> String {
        match self {
            Self::Preset(p) => p.tag().to_string(),
            Self::Custom(_) => format!("CUSTOM · {}×", self.native_scale()),
        }
    }

    pub fn intensity(&self) -> ResourceIntensity {
        match self {
            Self::Preset(p) => p.intensity(),
            Self::Custom(path) => {
                let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                if bytes < 15 * 1024 * 1024 {
                    ResourceIntensity::Light
                } else if bytes < 70 * 1024 * 1024 {
                    ResourceIntensity::Balanced
                } else {
                    ResourceIntensity::Heavy
                }
            }
        }
    }

    pub fn approx_size_mb(&self) -> f32 {
        match self {
            Self::Preset(p) => p.approx_size_mb(),
            Self::Custom(path) => std::fs::metadata(path)
                .map(|m| m.len() as f32 / (1024.0 * 1024.0))
                .unwrap_or(0.0),
        }
    }

    pub fn summary(&self) -> &'static str {
        match self {
            Self::Preset(p) => p.summary(),
            Self::Custom(_) => "User-supplied local ONNX model discovered in the Velox models folder.",
        }
    }

    pub fn native_scale(&self) -> usize {
        match self {
            Self::Preset(p) => p.native_scale(),
            Self::Custom(path) => infer_scale_from_filename(path),
        }
    }

    pub fn file_slug(&self) -> String {
        match self {
            Self::Preset(p) => p.file_slug().to_string(),
            Self::Custom(path) => {
                let raw = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("custom");
                let slug: String = raw
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
                    .take(24)
                    .collect();
                let trimmed = slug.trim_matches('_');
                if trimmed.is_empty() {
                    "custom".to_string()
                } else {
                    trimmed.to_string()
                }
            }
        }
    }

    pub fn is_heavy_transformer(&self) -> bool {
        match self {
            Self::Preset(p) => p.is_heavy_transformer(),
            Self::Custom(_) => self.intensity() == ResourceIntensity::Heavy,
        }
    }
}

/// Infers super-resolution scale factor from an ONNX filename (e.g. `2x-SPAN.onnx` -> 2, `1x-DeJPEG.onnx` -> 1).
pub fn infer_scale_from_filename(path: &Path) -> usize {
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("1x") || name.contains("x1") || name.contains("denoise") || name.contains("scunet") {
        1
    } else if name.contains("2x") || name.contains("x2") {
        2
    } else if name.contains("8x") || name.contains("x8") {
        8
    } else {
        4
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SavedWindowBounds {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    #[serde(default)]
    pub theme: ThemeMode,
    pub resolution: TargetResolution,
    #[serde(default)]
    pub custom_resolution: CustomResolution,
    pub image_format: ImageFormat,
    pub video_codec: VideoCodec,
    pub target_fps: TargetFps,
    #[serde(default)]
    pub model: ModelSelection,
    pub advanced: AdvancedOptions,
    #[serde(default)]
    pub window_bounds: Option<SavedWindowBounds>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Paper,
            resolution: TargetResolution::Scale4x,
            custom_resolution: CustomResolution::default(),
            image_format: ImageFormat::Png,
            video_codec: VideoCodec::H265,
            target_fps: TargetFps::Original,
            model: ModelSelection::default(),
            advanced: AdvancedOptions::default(),
            window_bounds: None,
        }
    }
}

impl AppSettings {
    fn path() -> PathBuf {
        let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("velox").join("settings.json")
    }

    pub fn load() -> Self {
        std::fs::read_to_string(Self::path())
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let path = Self::path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, json);
        }
    }
}

#[derive(Debug, Clone)]
pub struct MediaInfo {
    pub path: PathBuf,
    pub thumbnail_path: Option<PathBuf>,
    pub kind: MediaKind,
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub frame_count: Option<u64>,
    pub duration_secs: Option<f64>,
    pub audio_codec: Option<String>,
}

impl MediaInfo {
    pub fn filename(&self) -> Cow<'_, str> {
        self.path
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or(Cow::Borrowed("unknown"))
    }
}

#[derive(Debug, Clone)]
pub struct UpscaleRequest {
    pub media: MediaInfo,
    pub resolution: TargetResolution,
    pub custom_resolution: CustomResolution,
    pub image_format: ImageFormat,
    pub video_codec: VideoCodec,
    pub target_fps: TargetFps,
    pub model: ModelSelection,
    pub advanced: AdvancedOptions,
}

impl UpscaleRequest {
    /// Returns a non-destructive output path that includes the model slug and auto-increments
    /// (`_2`, `_3`, ...) if a file with the same name already exists.
    pub fn output_path(&self) -> PathBuf {
        let stem = self
            .media
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let ext = match self.media.kind {
            MediaKind::Image => self.image_format.ext(),
            MediaKind::Video => self.video_codec.ext(),
        };
        let is_video = self.media.kind == MediaKind::Video;
        let (out_w, out_h) = self.resolution.compute_dims(
            self.media.width,
            self.media.height,
            is_video,
            self.custom_resolution,
        );
        let suffix = self.resolution.file_suffix(out_w, out_h);
        let model_slug = self.model.file_slug();
        let fps_tag = if is_video {
            match self.target_fps {
                TargetFps::Original => "",
                TargetFps::Fps60 => "_60fps",
                TargetFps::Double => "_2xfps",
            }
        } else {
            ""
        };
        let parent = self
            .advanced
            .output_dir
            .as_deref()
            .or_else(|| self.media.path.parent())
            .unwrap_or_else(|| Path::new("."));
        let base_stem = format!("{stem}_velox_{model_slug}_{suffix}{fps_tag}");
        unique_output_path(parent, &base_stem, ext)
    }
}

fn unique_output_path(parent: &Path, base_stem: &str, ext: &str) -> PathBuf {
    let first = parent.join(format!("{base_stem}.{ext}"));
    if !first.exists() {
        return first;
    }
    for n in 2..10_000u32 {
        let candidate = parent.join(format!("{base_stem}_{n}.{ext}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    first
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramTier {
    Low,
    Medium,
    High,
}

impl VramTier {
    pub fn from_vram_mib(vram_mib: Option<u64>) -> Self {
        match vram_mib {
            Some(mib) if mib >= 15_360 => Self::High,
            Some(mib) if mib < 7_680 => Self::Low,
            _ => Self::Medium,
        }
    }

    pub fn auto_max_tile_px(self, is_heavy_transformer: bool) -> usize {
        match (self, is_heavy_transformer) {
            (Self::High, true) => 384,
            (Self::High, false) => 768,
            (Self::Medium, true) => 256,
            (Self::Medium, false) => 512,
            (Self::Low, true) => 192,
            (Self::Low, false) => 384,
        }
    }

    pub fn max_direct_pixels(self, is_heavy_transformer: bool) -> usize {
        match (self, is_heavy_transformer) {
            (Self::High, true) => 384 * 384,
            (Self::High, false) => 1280 * 720,
            (Self::Medium, true) => 256 * 256,
            (Self::Medium, false) => 640 * 512,
            (Self::Low, true) => 192 * 192,
            (Self::Low, false) => 512 * 384,
        }
    }

    pub fn recommended_video_batch(self, pixels: usize) -> usize {
        match self {
            Self::High => {
                if pixels <= 320 * 240 {
                    12
                } else if pixels <= 640 * 360 {
                    6
                } else if pixels <= 854 * 480 {
                    4
                } else if pixels <= 1280 * 720 {
                    2
                } else {
                    1
                }
            }
            Self::Medium => {
                if pixels <= 320 * 240 {
                    8
                } else if pixels <= 640 * 360 {
                    4
                } else if pixels <= 854 * 480 {
                    2
                } else {
                    1
                }
            }
            Self::Low => {
                if pixels <= 320 * 240 {
                    2
                } else {
                    1
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SystemCaps {
    pub gpu_name: String,
    pub vram_tier: VramTier,
    pub nvidia_compute_cap: Option<(u32, u32)>,
    pub nvenc_supports_split_encode: bool,
    pub vaapi_device: Option<String>,
    pub h264_encoder: &'static str,
    pub h265_encoder: &'static str,
    pub av1_encoder: &'static str,
    pub hw_accel_label: &'static str,
    pub has_ffmpeg: bool,
}

impl SystemCaps {
    pub fn encoder_for(&self, codec: VideoCodec) -> &'static str {
        match codec {
            VideoCodec::H264 => self.h264_encoder,
            VideoCodec::H265 => self.h265_encoder,
            VideoCodec::Av1 => self.av1_encoder,
        }
    }

    pub fn is_nvidia_ada_or_newer(&self) -> bool {
        self.nvidia_compute_cap.is_some_and(|cc| cc >= (8, 9))
    }
}

#[derive(Debug, Clone)]
pub enum ProgressEvent {
    Status(String),
    ModelDownload {
        downloaded: u64,
        total: Option<u64>,
    },
    Progress {
        fraction: f32,
        current_frame: u64,
        total_frames: u64,
        fps: f64,
        elapsed_secs: f64,
    },
    BatchItemStarted {
        index: usize,
        total: usize,
        filename: String,
    },
    Finished {
        output_path: PathBuf,
        elapsed_secs: f64,
        avg_fps: Option<f64>,
        completed_count: usize,
    },
    Cancelled,
    Failed(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_dims_scales_and_presets() {
        let custom = CustomResolution::default();
        assert_eq!(TargetResolution::Scale1x.compute_dims(640, 360, false, custom), (640, 360));
        assert_eq!(TargetResolution::Scale2x.compute_dims(480, 270, false, custom), (960, 540));
        assert_eq!(TargetResolution::Scale4x.compute_dims(480, 270, false, custom), (1920, 1080));
        assert_eq!(TargetResolution::P1080.compute_dims(640, 360, true, custom), (1920, 1080));
        assert_eq!(TargetResolution::P1440.compute_dims(640, 360, true, custom), (2560, 1440));
        assert_eq!(TargetResolution::P4K.compute_dims(640, 360, true, custom), (3840, 2160));
        assert_eq!(
            TargetResolution::Custom.compute_dims(
                640,
                360,
                false,
                CustomResolution { axis: CustomAxis::Width, value: 1600 }
            ),
            (1600, 900)
        );
        assert_eq!(
            TargetResolution::Custom.compute_dims(
                640,
                360,
                true,
                CustomResolution { axis: CustomAxis::Height, value: 721 }
            ),
            (1282, 722)
        );
    }

    #[test]
    fn compute_dims_portrait_and_video_even_alignment() {
        let custom = CustomResolution::default();
        let (w, h) = TargetResolution::P1080.compute_dims(361, 641, true, custom);
        assert_eq!(w, 1080);
        assert_eq!(h % 2, 0);
        assert_eq!(TargetResolution::Scale2x.compute_dims(3, 5, true, custom), (6, 10));
    }

    #[test]
    fn compute_dims_handles_zero_and_tiny_inputs() {
        let custom = CustomResolution::default();
        assert_eq!(TargetResolution::P1080.compute_dims(0, 0, true, custom), (1080, 1080));
        assert_eq!(TargetResolution::Scale2x.compute_dims(0, 0, false, custom), (2, 2));
    }

    #[test]
    fn target_fps_resolution_math() {
        assert_eq!(TargetFps::Original.resolve_output_fps(24.0), None);
        assert_eq!(TargetFps::Fps60.resolve_output_fps(24.0), Some(60.0));
        assert_eq!(TargetFps::Fps60.resolve_output_fps(60.0), None);
        assert_eq!(TargetFps::Double.resolve_output_fps(24.0), Some(48.0));
    }

    #[test]
    fn custom_onnx_scale_inference() {
        assert_eq!(infer_scale_from_filename(Path::new("1x-DeJPEG.onnx")), 1);
        assert_eq!(infer_scale_from_filename(Path::new("SCUNet-PSNR.onnx")), 1);
        assert_eq!(infer_scale_from_filename(Path::new("2x-SPAN.onnx")), 2);
        assert_eq!(infer_scale_from_filename(Path::new("4x-LSDIR.onnx")), 4);
        assert_eq!(infer_scale_from_filename(Path::new("8x-Super.onnx")), 8);
        assert_eq!(infer_scale_from_filename(Path::new("mystery.onnx")), 4);
    }

    #[test]
    fn media_kind_and_output_path() {
        assert_eq!(MediaKind::from_path(Path::new("photo.PNG")), Some(MediaKind::Image));
        assert_eq!(MediaKind::from_path(Path::new("clip.mkv")), Some(MediaKind::Video));
        assert_eq!(MediaKind::from_path(Path::new("notes.txt")), None);

        let req = UpscaleRequest {
            media: MediaInfo {
                path: PathBuf::from("C:/tmp/clip.mp4"),
                thumbnail_path: None,
                kind: MediaKind::Video,
                width: 480,
                height: 270,
                fps: Some(24.0),
                frame_count: Some(48),
                duration_secs: Some(2.0),
                audio_codec: Some("aac".into()),
            },
            resolution: TargetResolution::Scale4x,
            custom_resolution: CustomResolution::default(),
            image_format: ImageFormat::Png,
            video_codec: VideoCodec::H265,
            target_fps: TargetFps::Fps60,
            model: ModelSelection::Preset(ModelPreset::FastV3),
            advanced: AdvancedOptions {
                output_dir: Some(PathBuf::from("C:/out")),
                ..AdvancedOptions::default()
            },
        };
        assert_eq!(req.output_path(), PathBuf::from("C:/out/clip_velox_turbo_4x_60fps.mp4"));
    }

    #[test]
    fn vram_tiers_and_auto_tile_sizing() {
        assert_eq!(VramTier::from_vram_mib(Some(16_303)), VramTier::High);
        assert_eq!(VramTier::from_vram_mib(Some(12_288)), VramTier::Medium);
        assert_eq!(VramTier::from_vram_mib(Some(8_192)), VramTier::Medium);
        assert_eq!(VramTier::from_vram_mib(Some(6_144)), VramTier::Low);
        assert_eq!(VramTier::from_vram_mib(None), VramTier::Medium);

        assert_eq!(TileSizeOption::Auto.max_tile_px(false, VramTier::High), 768);
        assert_eq!(TileSizeOption::Auto.max_tile_px(true, VramTier::High), 384);
        assert_eq!(TileSizeOption::Auto.max_tile_px(false, VramTier::Medium), 512);
        assert_eq!(TileSizeOption::Auto.max_tile_px(false, VramTier::Low), 384);
        assert_eq!(TileSizeOption::Px256.max_tile_px(false, VramTier::High), 256);

        assert_eq!(VramTier::High.max_direct_pixels(false), 1280 * 720);
        assert_eq!(VramTier::Low.max_direct_pixels(true), 192 * 192);
        assert_eq!(VramTier::High.recommended_video_batch(320 * 240), 12);
        assert_eq!(VramTier::Medium.recommended_video_batch(640 * 360), 4);
        assert_eq!(VramTier::Low.recommended_video_batch(640 * 360), 1);
    }
}
