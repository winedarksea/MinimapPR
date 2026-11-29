//! Per-source stem files + `stems/manifest.json` (opt-in, `--stems`).
//!
//! Layout inside the bundle zip (the mixture entries are untouched):
//!
//! ```text
//! stems/manifest.json
//! stems/{node_id}/{stem_id}.npy
//! ```
//!
//! Each `.npy` is a NumPy format-1.0 array, dtype `<f4` (little-endian
//! float32), C order, shape `(channel_count, frame_count)`; row i is the
//! node's channel `channel_sensor_ids[i]` (same order as the mixture WAV and
//! `manifest.json`). Units are digital full scale, the same scale as the
//! mixture WAV after `int16 / 32767.0`, but unclipped and unquantised.
//! `frame_count` equals the mixture WAV's frame count (capture dropouts are
//! applied identically: reported → zeros, silent → removed).
//!
//! Stage (`stage` key): `receiver_linear_chain_pre_limiter` — identical
//! propagation (direct, ground, reflector and body-conduction paths, 1/r,
//! air absorption, Doppler, receiver clock offset/drift) and the full linear
//! receive chain (pocket gates, capsule shadow, mic response, route-change
//! band-limit), stopped before the soft limiter / clip and PCM16
//! quantisation. Summing every stem in `stems` (sources plus the
//! `background_noise` stem) reproduces the pre-limiter mixture to f32
//! rounding; it differs from the WAV only by limiter, clip and quantisation.
//!
//! Manifest keys: `schema_version`, `kind`, `stage`, `sample_rate_hz`,
//! `dtype`, `array_layout`, `units`, `dropouts_applied`,
//! `sum_of_stems_equals`, `nodes[] {node_id, channel_sensor_ids,
//! frame_count}`, `stems[] {stem_id, stem_kind, label, label_category,
//! species, individual_id, files {node_id: path}, emissions[]}`, where each
//! emission has `emission_id`, `start_s`, `end_s`, `start_ns`, `end_ns`,
//! `level_db_spl_at_1m`, `generator_kind`, `clip` (the scenario call
//! generator, e.g. `{kind: wav_file, path, …}`, or null for knob-generated
//! sound), `trajectory_m` (`[t_s, x, y, z]` rows in the site ENU frame, one
//! row for a stationary source), `position_m` (mid-emission position) and
//! `emitting_device_id`.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use super::manifest::channel_sensor_ids;
use crate::physics::constants::NANOSECONDS_PER_SECOND;
use crate::render::stems::{SourceStemGroup, StemSourceKind, STEM_STAGE_NAME};
use crate::render::RenderedDevice;
use crate::scenario::Scenario;
use crate::world::{EmissionRecord, PlannedEmission, WorldPlan};

pub const STEM_MANIFEST_PATH: &str = "stems/manifest.json";
pub const STEM_MANIFEST_KIND: &str = "minimappr_sim_source_stems";
pub const STEM_MANIFEST_SCHEMA_VERSION: u32 = 1;

pub fn stem_file_path(node_id: &str, stem_id: &str) -> String {
    format!("stems/{node_id}/{stem_id}.npy")
}

/// Scenario call generators keyed by the event id the planner gives them,
/// so stems can name their source clip (knob sources have no entry).
pub fn scripted_call_generators(scenario: &Scenario) -> Result<BTreeMap<String, Value>, String> {
    let mut generators = BTreeMap::new();
    for source in &scenario.sources {
        for (call_index, call) in source.calls.iter().enumerate() {
            let event_id = call
                .event_id
                .clone()
                .unwrap_or_else(|| format!("sim-{}-{:03}", source.individual_id, call_index + 1));
            let generator = serde_json::to_value(&call.generator)
                .map_err(|e| format!("generator of {event_id} → JSON: {e}"))?;
            generators.insert(event_id, generator);
        }
    }
    Ok(generators)
}

fn true_time_ns(scenario: &Scenario, time_s: f64) -> i64 {
    scenario.site.start_time_ns + (time_s * NANOSECONDS_PER_SECOND).round() as i64
}

fn emission_json(
    plan: &WorldPlan,
    scenario: &Scenario,
    emission: &PlannedEmission,
    generators: &BTreeMap<String, Value>,
) -> Value {
    let start_s = emission.start_time_s;
    let end_s = start_s + emission.duration_s(plan.sample_rate_hz);
    let (level_db_spl_at_1m, generator_kind) = match &emission.record {
        EmissionRecord::BirdCall(r) => (r.level_db_spl_at_1m, r.generator_kind.clone()),
        EmissionRecord::Chirp(r) => (r.level_db_spl_at_1m, "chirp".to_string()),
        EmissionRecord::Distractor(r) => (r.level_db_spl_at_1m, r.kind.to_string()),
    };
    json!({
        "emission_id": emission.emission_id,
        "start_s": start_s,
        "end_s": end_s,
        "start_ns": true_time_ns(scenario, start_s),
        "end_ns": true_time_ns(scenario, end_s),
        "level_db_spl_at_1m": level_db_spl_at_1m,
        "generator_kind": generator_kind,
        "clip": generators.get(&emission.emission_id).cloned().unwrap_or(Value::Null),
        "trajectory_m": emission.trajectory.to_rows(),
        "position_m": emission.trajectory.midpoint_position(start_s, end_s),
        "emitting_device_id": emission.emitting_device_index.map(|i| plan.devices[i].device_id.clone()),
    })
}

/// Label metadata of the group's first emission (`label`, `label_category`,
/// `species`, `individual_id`).
fn label_fields(plan: &WorldPlan, group: &SourceStemGroup) -> (Value, Value, Value, Value) {
    let Some(&first) = group.emission_indices.first() else {
        return (json!(group.stem_id), Value::Null, json!([]), Value::Null);
    };
    match &plan.emissions[first].record {
        EmissionRecord::BirdCall(r) => (
            json!(r.label),
            json!(r.label_category),
            json!(r.species),
            json!(r.individual_id),
        ),
        EmissionRecord::Chirp(r) => (
            json!(format!("sync chirp ({})", r.device_id)),
            json!("chirp"),
            json!([]),
            Value::Null,
        ),
        EmissionRecord::Distractor(r) => (json!(r.kind), json!(r.kind), json!([]), Value::Null),
    }
}

/// One `stems[]` entry; `files` maps node id → stem path for every device.
pub fn stem_entry(
    plan: &WorldPlan,
    scenario: &Scenario,
    group: &SourceStemGroup,
    generators: &BTreeMap<String, Value>,
) -> Value {
    let (label, label_category, species, individual_id) = label_fields(plan, group);
    let files: serde_json::Map<String, Value> = plan
        .devices
        .iter()
        .map(|d| {
            (
                d.device_id.clone(),
                json!(stem_file_path(&d.device_id, &group.stem_id)),
            )
        })
        .collect();
    let emissions: Vec<Value> = group
        .emission_indices
        .iter()
        .map(|&i| emission_json(plan, scenario, &plan.emissions[i], generators))
        .collect();
    json!({
        "stem_id": group.stem_id,
        "stem_kind": group.source_kind.name(),
        "is_background_noise": group.source_kind == StemSourceKind::BackgroundNoise,
        "label": label,
        "label_category": label_category,
        "species": species,
        "individual_id": individual_id,
        "files": files,
        "emissions": emissions,
    })
}

/// The complete stem manifest. `frame_counts` comes from the rendered
/// mixture (one entry per device, plan order).
pub fn build_stem_manifest(
    plan: &WorldPlan,
    scenario: &Scenario,
    rendered_mixture: &[RenderedDevice],
    stem_entries: Vec<Value>,
) -> Value {
    let nodes: Vec<Value> = plan
        .devices
        .iter()
        .zip(rendered_mixture)
        .map(|(device, rendered)| {
            json!({
                "node_id": device.device_id,
                "channel_sensor_ids": channel_sensor_ids(device),
                "frame_count": rendered.channels.iter().map(Vec::len).max().unwrap_or(0),
            })
        })
        .collect();
    json!({
        "schema_version": STEM_MANIFEST_SCHEMA_VERSION,
        "kind": STEM_MANIFEST_KIND,
        "stage": STEM_STAGE_NAME,
        "sample_rate_hz": scenario.sample_rate_hz,
        "dtype": "<f4",
        "array_layout": "channels_first",
        "units": "digital_full_scale",
        "dropouts_applied": true,
        "sum_of_stems_equals": "pre_limiter_mixture",
        "nodes": nodes,
        "stems": stem_entries,
    })
}
