//! Tells the server which way a PTZ camera faces, so it can aim at site positions.
//!
//! Quick: point the camera at a known place and enter where it is. Accurate:
//! record printed AprilTags, enter their tape-measured positions, and fit.

use crate::api::{camera_calibration_action, get_camera_calibration, CalibrationAction};
use crate::components::draft::{values_to_send, NumberDraft};
use crate::components::number_field::{NumberField, NumberInput};
use crate::components::number_rules::{json_number, NumberRules};
use crate::panels::ptz_controls::camera_is_answering;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct CalibrationState {
    #[serde(default)]
    pub supported: bool,
    pub camera_position_m: Option<[f64; 3]>,
    pub calibration: Option<SavedCalibration>,
    #[serde(default)]
    pub outdated_by: Vec<String>,
    #[serde(default)]
    pub checked_since_connect: bool,
    #[serde(default)]
    pub recorded_tag_ids: Vec<u32>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct SavedCalibration {
    pub report: FitReport,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct FitReport {
    #[serde(default)]
    pub method: String,
    pub level_mount_reason: Option<String>,
    pub aim_uncertainty_deg: Option<f64>,
    #[serde(default)]
    pub relative_to_camera: bool,
    #[serde(default)]
    pub tags: Vec<TagReport>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct TagReport {
    pub tag_id: u32,
    pub position_m: [f64; 3],
    pub error_deg: f64,
    pub error_deg_without_itself: Option<f64>,
}

fn describe_calibration(state: &CalibrationState) -> String {
    let Some(calibration) = &state.calibration else {
        return "Not calibrated: the camera cannot aim at map positions yet.".to_string();
    };
    if !state.outdated_by.is_empty() {
        let changed = state.outdated_by.join(", ").replace('_', " ");
        return format!("Outdated: {changed} changed since the calibration. Calibrate again.");
    }
    let report = &calibration.report;
    if report.method == "pointed_at" {
        return "Rough calibration from one point, taking the mount as level.".to_string();
    }
    let accuracy = report
        .aim_uncertainty_deg
        .map(|degrees| format!(" Expected aim error about {degrees:.1}°."))
        .unwrap_or_default();
    let mount = match report.level_mount_reason.as_deref() {
        Some("too_few_points") => " Taken as level: finding a lean needs 3 tags or more.",
        Some(_) => " Taken as level: the tags are too close together to find a lean.",
        None => "",
    };
    // Its error is always 0 then, whatever was typed.
    let single = if report.tags.len() == 1 { " With one tag a wrong measurement cannot be noticed." } else { "" };
    let check = if state.checked_since_connect {
        ""
    } else {
        " Not checked since the camera connected: after a power cut its motor count can be off."
    };
    format!("Calibrated with {} tag(s).{accuracy}{mount}{single}{check}", report.tags.len())
}

/// What was typed for one camera but not yet used. The server forgets recorded tags
/// when it restarts, which removes their rows; tape measurements must survive that.
#[derive(Clone, Default)]
pub struct CalibrationDraft {
    positions: HashMap<u32, [String; 3]>,
    from_camera: Option<bool>,
}

/// Drafts by node id, provided by the page around this form.
#[derive(Clone, Copy)]
pub struct CalibrationDrafts(StoredValue<HashMap<String, CalibrationDraft>>);

impl CalibrationDrafts {
    pub fn new() -> Self {
        Self(StoredValue::new(HashMap::new()))
    }

    fn get(self, node_id: &str) -> CalibrationDraft {
        self.0.with_value(|drafts| drafts.get(node_id).cloned()).unwrap_or_default()
    }

    fn change(self, node_id: String, change: impl FnOnce(&mut CalibrationDraft)) {
        self.0.update_value(|drafts| change(drafts.entry(node_id).or_default()));
    }
}

const COORDINATE: NumberRules = NumberRules::required();
/// A tag that was not measured may stay blank.
const TAG_COORDINATE: NumberRules = NumberRules::optional();

/// East, north and up as typed for one tag.
type PositionInputs = [RwSignal<String>; 3];

fn parse_position(texts: &[String; 3]) -> Result<Option<[f64; 3]>, String> {
    if texts.iter().all(|text| text.trim().is_empty()) {
        return Ok(None);
    }
    let mut position = [0.0; 3];
    for (value, text) in position.iter_mut().zip(texts) {
        *value = COORDINATE
            .parse(text)
            .ok()
            .flatten()
            .ok_or_else(|| "Enter east, north and up in meters for each tag, or leave all three empty".to_string())?;
    }
    Ok(Some(position))
}

/// Not for a lone sign: it is the start of a number. "Calibrate" still refuses it.
fn tag_coordinate_error(text: &str) -> Option<String> {
    if matches!(text.trim(), "-" | "+") {
        return None;
    }
    TAG_COORDINATE.parse(text).err()
}

#[component]
pub fn CameraCalibration(
    node_id: String,
    /// Changes when the node was saved.
    refetch_on: Signal<()>,
) -> impl IntoView {
    let state: RwSignal<Option<CalibrationState>> = RwSignal::new(None);
    let busy = RwSignal::new(false);
    let message: RwSignal<Option<String>> = RwSignal::new(None);
    let pointed_at = ["East (m)", "North (m)"].map(|label| NumberDraft::starting_with(label, COORDINATE, ""));
    let drafts = use_context::<CalibrationDrafts>().unwrap_or_else(CalibrationDrafts::new);
    let from_camera = RwSignal::new(drafts.get(&node_id).from_camera.unwrap_or(false));
    let answering = camera_is_answering(node_id.clone());
    let node_id = StoredValue::new(node_id);
    // Kept apart from the server's answers, so recording another tag does not clear them.
    let tag_inputs: RwSignal<Vec<(u32, PositionInputs)>> = RwSignal::new(Vec::new());

    let apply_state = move |new_state: CalibrationState| {
        let draft = drafts.get(&node_id.get_value());
        tag_inputs.update(|inputs| {
            for tag_id in &new_state.recorded_tag_ids {
                if inputs.iter().any(|(id, _)| id == tag_id) {
                    continue;
                }
                let saved = new_state.calibration.as_ref().and_then(|calibration| {
                    calibration.report.tags.iter().find(|tag| tag.tag_id == *tag_id).map(|tag| tag.position_m)
                });
                let texts = draft
                    .positions
                    .get(tag_id)
                    .cloned()
                    .or_else(|| saved.map(|position| position.map(|value| value.to_string())))
                    .unwrap_or_default();
                inputs.push((*tag_id, texts.map(RwSignal::new)));
            }
            inputs.retain(|(id, _)| new_state.recorded_tag_ids.contains(id));
            inputs.sort_by_key(|(id, _)| *id);
        });
        state.set(Some(new_state));
    };

    Effect::new(move |_| {
        answering.track();
        refetch_on.track();
        spawn_local(async move {
            let Some(id) = node_id.try_get_value() else { return };
            // An unsupported or unconnected camera shows no calibration at all.
            let Ok(loaded) = get_camera_calibration(&id).await else { return };
            if state.try_get_untracked().is_none() {
                return; // The page was left.
            }
            if let (Some(calibration), None) = (&loaded.calibration, drafts.get(&id).from_camera) {
                from_camera.set(calibration.report.relative_to_camera);
            }
            apply_state(loaded);
        });
    });

    let run = move |action: CalibrationAction, body: serde_json::Value, doing: &'static str| {
        busy.set(true);
        message.set(Some(doing.to_string()));
        spawn_local(async move {
            let (outcome, new_state) = camera_calibration_action(&node_id.get_value(), action, &body).await;
            if busy.try_set(false).is_some() {
                return; // The page was left.
            }
            if action == CalibrationAction::Clear && outcome.is_ok() {
                drafts.change(node_id.get_value(), |draft| *draft = CalibrationDraft::default());
            }
            if let Some(new_state) = new_state {
                apply_state(new_state);
            }
            message.set(outcome.err());
        });
    };

    let set_heading = move |_| {
        match values_to_send(pointed_at) {
            Ok(point) => run(
                CalibrationAction::PointedAt,
                json!({"point": point.map(|coordinate| coordinate.map(json_number))}),
                "Saving…",
            ),
            Err(problem) => message.set(Some(problem)),
        }
    };
    let fit_tags = move |_| {
        let mut tags = Vec::new();
        for (tag_id, inputs) in tag_inputs.get_untracked() {
            match parse_position(&inputs.map(|input| input.get_untracked())) {
                Ok(Some(position)) => tags.push(json!({"tag_id": tag_id, "position_m": position})),
                Ok(None) => {}
                Err(problem) => {
                    message.set(Some(format!("Tag {tag_id}: {problem}")));
                    return;
                }
            }
        }
        if tags.is_empty() {
            message.set(Some("Enter the measured position of at least one tag".to_string()));
            return;
        }
        run(
            CalibrationAction::Fit,
            json!({"tags": tags, "relative_to_camera": from_camera.get_untracked()}),
            "Calculating…",
        );
    };

    let tag_errors = move |tag_id: u32| {
        state.with(|state| {
            let calibration = state.as_ref()?.calibration.as_ref()?;
            let tag = calibration.report.tags.iter().find(|tag| tag.tag_id == tag_id)?;
            let alone = tag
                .error_deg_without_itself
                .map(|degrees| format!(" ({degrees:.1}° judged by the others)"))
                .unwrap_or_default();
            Some(format!("{:.1}° off{alone}", tag.error_deg))
        })
    };

    let supported = Memo::new(move |_| state.with(|state| state.as_ref().is_some_and(|state| state.supported)));
    view! {
        {move || supported.get().then(|| view! {
            <div class="node-field-block ptz-calibration">
                <h4>"Calibration"</h4>
                <p role="status">{move || state.with(|state| state.as_ref().map(describe_calibration))}</p>

                <p class="muted">
                    "Rough: center the camera on something, then enter where that is on the map."
                </p>
                <div class="ptz-calibration-row">
                    {pointed_at.into_iter().map(|draft| view! {
                        <label class="node-inline-field">
                            {draft.label}
                            <NumberField draft=draft />
                        </label>
                    }).collect_view()}
                    <button class="btn-sm" disabled=move || busy.get() on:click=set_heading>
                        "I'm looking at this point"
                    </button>
                </div>

                <p class="muted">
                    "Accurate: put 4 to 6 printed tags around the camera. For each one, turn the camera until the tag is in the picture and record it."
                </p>
                <button class="btn-sm btn-primary" disabled=move || busy.get()
                    title="The camera turns to center each tag it sees"
                    on:click=move |_| run(CalibrationAction::Survey, json!({}), "Centering the tags in view. The camera is moving…")
                >"Record tags in view (moves the camera)"</button>
                {move || (!tag_inputs.with(Vec::is_empty)).then(|| view! {
                    <label class="ptz-calibration-row">
                        <input type="checkbox" prop:checked=move || from_camera.get()
                            on:change=move |ev| {
                                let checked = event_target_checked(&ev);
                                from_camera.set(checked);
                                drafts.change(node_id.get_value(), |draft| draft.from_camera = Some(checked));
                            } />
                        "Positions are measured from the camera, not from the site origin"
                    </label>
                    <For each=move || tag_inputs.get() key=|(tag_id, _)| *tag_id let:row>
                        <div class="ptz-calibration-row">
                            <strong>{format!("Tag {}", row.0)}</strong>
                            {["East", "North", "Up"].into_iter().zip(row.1).map(|(label, input)| view! {
                                <label class="node-inline-field">
                                    {label}
                                    <NumberInput
                                        label=format!("Tag {} {label} (m)", row.0)
                                        rules=TAG_COORDINATE
                                        text=input
                                        error=Signal::derive(move || tag_coordinate_error(&input.get()))
                                        on_text=Callback::new(move |text| {
                                            input.set(text);
                                            let texts = row.1.map(|text| text.get_untracked());
                                            drafts.change(node_id.get_value(), |draft| {
                                                draft.positions.insert(row.0, texts);
                                            });
                                        }) />
                                </label>
                            }).collect_view()}
                            <span class="muted">{move || tag_errors(row.0)}</span>
                        </div>
                    </For>
                    <button class="btn-sm btn-primary" disabled=move || busy.get() on:click=fit_tags>"Calibrate"</button>
                })}
                {move || state.with(|state| state.as_ref().is_some_and(|state| {
                    state.calibration.as_ref().is_some_and(|calibration| !calibration.report.tags.is_empty())
                })).then(|| view! {
                    <button class="btn-sm" disabled=move || busy.get()
                        title="The camera turns to a tag if none is in view"
                        on:click=move |_| run(CalibrationAction::Check, json!({}), "Looking for a tag. The camera may move…")
                    >"Check against the tags (may move the camera)"</button>
                })}
                {move || state.with(|state| state.as_ref().is_some_and(|state| {
                    state.calibration.is_some() || !state.recorded_tag_ids.is_empty()
                })).then(|| view! {
                    <button class="btn-sm" disabled=move || busy.get()
                        on:click=move |_| run(CalibrationAction::Clear, json!({}), "Clearing…")
                    >"Clear calibration and tags"</button>
                })}
                {move || message.get().map(|text| view! { <p role="status">{text}</p> })}
            </div>
        })}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(report: serde_json::Value, outdated_by: &[&str]) -> CalibrationState {
        serde_json::from_value(json!({
            "supported": true,
            "camera_position_m": [0.0, 0.0, 2.0],
            "calibration": {"report": report, "mount": {"heading_deg": 1.0}},
            "checked_since_connect": true,
            "outdated_by": outdated_by,
            "recorded_tag_ids": [0],
        }))
        .unwrap()
    }

    #[test]
    fn calibration_is_described_with_its_limits() {
        assert!(describe_calibration(&CalibrationState::default()).starts_with("Not calibrated"));
        assert!(describe_calibration(&state(json!({"method": "pointed_at"}), &[])).starts_with("Rough"));
        let one_tag = json!({
            "method": "level_mount", "level_mount_reason": "too_few_points", "aim_uncertainty_deg": 0.62,
            "tags": [{"tag_id": 0, "position_m": [1.0, 2.0, 3.0], "error_deg": 0.0, "error_deg_without_itself": null}],
        });
        let text = describe_calibration(&state(one_tag.clone(), &[]));
        assert!(text.contains("1 tag(s)") && text.contains("0.6°") && text.contains("Taken as level") && text.contains("cannot be noticed"));
        assert!(describe_calibration(&state(one_tag, &["camera_position"])).contains("camera position changed"));
    }

    #[test]
    fn a_tag_position_is_whole_or_absent() {
        let texts = |values: [&str; 3]| values.map(String::from);
        assert_eq!(parse_position(&texts(["", " ", ""])), Ok(None));
        assert_eq!(parse_position(&texts(["1", "-2.5", "0"])), Ok(Some([1.0, -2.5, 0.0])));
        assert!(parse_position(&texts(["1", "", "0"])).is_err());
        for bad in ["NaN", "1e999", "-", "abc"] {
            assert!(parse_position(&texts(["1", bad, "0"])).is_err(), "{bad}");
        }
        assert!(parse_position(&texts(["-", "-", "-"])).is_err(), "typed signs are not an empty row");
    }
}
