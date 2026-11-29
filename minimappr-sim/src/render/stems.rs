//! Per-source stems: each source's contribution to every device mic,
//! rendered with exactly the mixture's propagation (paths, gains, delays,
//! reflections, absorption) and the mixture's linear receive chain (pocket
//! gates, capsule shadow, mic response, route-change band-limit), stopped
//! BEFORE the limiter/clip and PCM16 quantisation, with the device's capture
//! dropouts applied so stems align sample-for-sample with the mixture WAV.
//!
//! One extra stem carries the background (ambient + self) noise through the
//! same chain, so `sum(source stems) + noise stem == pre-limiter mixture`
//! (up to f32 accumulation rounding). Stems are rendered one source at a
//! time so memory stays at one source's worth of channels.

use std::collections::BTreeMap;

use super::receiver_chain::ReceiverChainStage;
use super::{
    allocate_silent_channels, finish_devices, render_acoustic_channels, EmissionRenderContext,
    RenderedDevice,
};
use crate::world::{EmissionRecord, PlannedEmission, WorldPlan};

/// Name of the stage stems are tapped at (written to the stem manifest).
pub const STEM_STAGE_NAME: &str = "receiver_linear_chain_pre_limiter";
/// Stem id of the background-noise stem.
pub const BACKGROUND_NOISE_STEM_ID: &str = "background_noise";

/// What produced a stem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StemSourceKind {
    /// All calls of one `individual_id` (scripted or knob-generated birds).
    BirdIndividual,
    /// All sync chirps emitted by one device (every round and speaker).
    DeviceChirps,
    /// One distractor emission (speech talker, clap).
    Distractor,
    /// Ambient + device self noise (no emissions).
    BackgroundNoise,
}

impl StemSourceKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::BirdIndividual => "bird_individual",
            Self::DeviceChirps => "device_chirps",
            Self::Distractor => "distractor",
            Self::BackgroundNoise => "background_noise",
        }
    }
}

/// One stem: a stable id and the plan emissions (indices into
/// `plan.emissions`, plan order) that it contains.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceStemGroup {
    pub stem_id: String,
    pub source_kind: StemSourceKind,
    pub emission_indices: Vec<usize>,
}

fn source_key(emission: &PlannedEmission) -> (StemSourceKind, String) {
    match &emission.record {
        EmissionRecord::BirdCall(record) => {
            (StemSourceKind::BirdIndividual, record.individual_id.clone())
        }
        EmissionRecord::Chirp(record) => (
            StemSourceKind::DeviceChirps,
            format!("chirp-{}", record.device_id),
        ),
        EmissionRecord::Distractor(_) => (StemSourceKind::Distractor, emission.emission_id.clone()),
    }
}

/// Make an id safe as a zip path component (ids come from scenario TOML).
pub fn file_safe_stem_id(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Group plan emissions into sources, ordered by first appearance in the
/// plan. Errors if two distinct sources sanitise to the same file id.
pub fn group_emissions_into_sources(plan: &WorldPlan) -> Result<Vec<SourceStemGroup>, String> {
    let mut groups: Vec<SourceStemGroup> = Vec::new();
    let mut index_by_key: BTreeMap<(StemSourceKind, String), usize> = BTreeMap::new();
    let mut raw_key_by_file_id: BTreeMap<String, (StemSourceKind, String)> = BTreeMap::new();
    for (emission_index, emission) in plan.emissions.iter().enumerate() {
        let key = source_key(emission);
        if let Some(&group_index) = index_by_key.get(&key) {
            groups[group_index].emission_indices.push(emission_index);
            continue;
        }
        let stem_id = file_safe_stem_id(&key.1);
        if stem_id == BACKGROUND_NOISE_STEM_ID {
            return Err(format!(
                "source id {stem_id} is reserved for the noise stem"
            ));
        }
        if let Some(previous) = raw_key_by_file_id.insert(stem_id.clone(), key.clone()) {
            return Err(format!(
                "sources {:?} and {:?} both map to stem id {stem_id}",
                previous.1, key.1
            ));
        }
        index_by_key.insert(key.clone(), groups.len());
        groups.push(SourceStemGroup {
            stem_id,
            source_kind: key.0,
            emission_indices: vec![emission_index],
        });
    }
    Ok(groups)
}

/// One source's stem on every device.
pub fn render_source_stem(
    plan: &WorldPlan,
    context: &EmissionRenderContext,
    group: &SourceStemGroup,
) -> Vec<RenderedDevice> {
    let emissions: Vec<&PlannedEmission> = group
        .emission_indices
        .iter()
        .map(|&index| &plan.emissions[index])
        .collect();
    let channels = render_acoustic_channels(plan, context, &emissions);
    finish_devices(plan, channels, ReceiverChainStage::PreLimiterSignalOnly)
}

/// The background-noise stem on every device (same noise streams as the mix).
pub fn render_background_noise_stem(plan: &WorldPlan) -> Vec<RenderedDevice> {
    finish_devices(
        plan,
        allocate_silent_channels(plan),
        ReceiverChainStage::PreLimiterWithBackgroundNoise,
    )
}

/// The mixture stopped before the limiter: what the stems sum to.
pub fn render_pre_limiter_mixture(plan: &WorldPlan) -> Vec<RenderedDevice> {
    let context = EmissionRenderContext::new(plan);
    let all_emissions: Vec<&PlannedEmission> = plan.emissions.iter().collect();
    let channels = render_acoustic_channels(plan, &context, &all_emissions);
    finish_devices(
        plan,
        channels,
        ReceiverChainStage::PreLimiterWithBackgroundNoise,
    )
}

/// Render every source stem and then the background-noise stem, handing
/// each to `sink` as soon as it is ready (bounded memory).
pub fn for_each_stem(
    plan: &WorldPlan,
    mut sink: impl FnMut(&SourceStemGroup, Vec<RenderedDevice>) -> Result<(), String>,
) -> Result<(), String> {
    let context = EmissionRenderContext::new(plan);
    for group in group_emissions_into_sources(plan)? {
        let rendered = render_source_stem(plan, &context, &group);
        sink(&group, rendered)?;
    }
    let noise_group = background_noise_group();
    sink(&noise_group, render_background_noise_stem(plan))
}

/// The pseudo-group describing the background-noise stem.
pub fn background_noise_group() -> SourceStemGroup {
    SourceStemGroup {
        stem_id: BACKGROUND_NOISE_STEM_ID.to_string(),
        source_kind: StemSourceKind::BackgroundNoise,
        emission_indices: Vec::new(),
    }
}
