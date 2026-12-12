//! On-device species classification plumbing shared by the Field PWA and
//! the phone FFI: when to classify (trigger → 3 s window scheduling) and
//! what the classifier sees (capture rate → 32 kHz BirdNET input). The
//! classifier itself (ONNX Runtime) lives in each shell.

pub mod config;
// Review round package 12: categories a session reports, apart from models.
pub mod reportable_sound_category;
pub mod session_region;
pub mod window_scheduler;
pub mod windowed_sinc_resampler;

pub use config::{
    ClassificationReportConfig, ClassificationWindowConfig, SessionRegionConfig, WindowedSincResamplerConfig, BIRDNET_INPUT_SAMPLE_RATE_HZ,
    BIRDNET_V3_CLASSIFIER_MODEL_ID,
};
pub use reportable_sound_category::{
    classifier_model_ids_for_categories, distinct_categories, stage1_detection_modes_for_categories, ReportableSoundCategory,
    ReportableSoundCategoryLabelTable,
};
pub use session_region::{next_session_region, rounded_session_region, SessionRegionError, SessionRegionFix};
pub use window_scheduler::{ClassificationWindowScheduler, ScheduledClassificationWindow};
pub use windowed_sinc_resampler::WindowedSincResampler;
