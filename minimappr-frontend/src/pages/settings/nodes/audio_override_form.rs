//! The per-node audio settings as they are typed, and the form around them
//! (`PATCH /api/v1/pipeline/nodes/{id}/audio`).

use super::audio_pipeline::{PipelineNode, PipelineNodeFeed};
use crate::api::readable_refusal;
use crate::components::draft::{not_saved, number_text, Draft};
use crate::components::meter::RmsMeter;
use crate::components::number_field::NumberInput;
use crate::components::number_rules::{json_number, NumberRules};
use crate::components::strip_chart::StripChart;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::{json, Value};

/// The server's `CHANNEL_GAIN_DB_LIMIT`.
const GAIN_DB: NumberRules = NumberRules::required().between(-60.0, 60.0);
/// 0 switches the filter off; blank is refused rather than taken for that.
const CUTOFF_HZ: NumberRules = NumberRules::required().at_least(0.0);
const SMOOTHING_OPTIONS: [&str; 3] = ["off", "ema_50ms", "ema_200ms"];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioOverrideTexts {
    mic_gains_db: Vec<String>,
    hp_hz: String,
    lp_hz: String,
    smoothing: String,
    stage_mode: bool,
    stage_json: String,
}

impl AudioOverrideTexts {
    /// A stored override wins over what the microphones report.
    pub fn from_node(node: &PipelineNode) -> Self {
        let first = node.mics.first();
        let stored = node.audio_override.clone().unwrap_or_default();
        let mut mic_gains_db: Vec<f64> = node.mics.iter().map(|mic| mic.gain_db).collect();
        for (index, gain_db) in stored.mic_gains_db.unwrap_or_default().into_iter().enumerate() {
            match mic_gains_db.get_mut(index) {
                Some(current) => *current = gain_db,
                None => mic_gains_db.push(gain_db),
            }
        }
        Self {
            mic_gains_db: mic_gains_db.into_iter().map(|gain_db| gain_db.to_string()).collect(),
            hp_hz: number_text(stored.hp_hz.or(first.map(|mic| mic.hp_hz))),
            lp_hz: number_text(stored.lp_hz.or(first.map(|mic| mic.lp_hz))),
            smoothing: stored
                .smoothing
                .or_else(|| first.map(|mic| mic.smoothing.clone()))
                .unwrap_or_else(|| SMOOTHING_OPTIONS[0].to_string()),
            stage_mode: stored.stages.as_ref().is_some_and(|stages| !stages.is_empty()),
            stage_json: format_stage_json(&stored.stages.unwrap_or_default()),
        }
    }

    fn request_body(&self) -> Result<Value, String> {
        if self.stage_mode {
            return Ok(json!({ "stages": parse_stage_json(&self.stage_json)? }));
        }
        let mut problems = Vec::new();
        let mut number = |label: String, rules: NumberRules, text: &str| match rules.parse(text) {
            Ok(value) => value.map(json_number),
            Err(problem) => {
                problems.push(format!("{label}: {problem}"));
                None
            }
        };
        let gains: Vec<Option<Value>> = self
            .mic_gains_db
            .iter()
            .enumerate()
            .map(|(index, text)| number(format!("Mic {} gain", index + 1), GAIN_DB, text))
            .collect();
        let hp_hz = number("HP (Hz)".to_string(), CUTOFF_HZ, &self.hp_hz);
        let lp_hz = number("LP (Hz)".to_string(), CUTOFF_HZ, &self.lp_hz);
        if !problems.is_empty() {
            return Err(problems.join("; "));
        }
        Ok(json!({
            // No known microphone: leave the gains alone.
            "mic_gains_db": (!gains.is_empty()).then_some(gains),
            "hp_hz": hp_hz,
            "lp_hz": lp_hz,
            "smoothing": self.smoothing,
            "stages": [],
        }))
    }
}

fn format_stage_json(stages: &[Value]) -> String {
    serde_json::to_string_pretty(stages).unwrap_or_else(|_| "[]".into())
}

fn default_stage_json() -> String {
    format_stage_json(&[json!({"type": "gain", "db": 0.0})])
}

fn parse_stage_json(stage_json: &str) -> Result<Vec<Value>, String> {
    let trimmed = stage_json.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    match serde_json::from_str(trimmed).map_err(|error| format!("Stage JSON parse error: {error}"))? {
        Value::Array(stages) => Ok(stages),
        _ => Err("Stage JSON must be a JSON array".into()),
    }
}

async fn patch_audio_override(node_id: &str, body: &Value) -> Result<(), String> {
    let url = format!("/api/v1/pipeline/nodes/{}/audio", encode_uri_component_pure(node_id));
    let answer = Request::patch(&url)
        .header("Content-Type", "application/json")
        .body(body.to_string())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if answer.ok() {
        return Ok(());
    }
    Err(readable_refusal(&answer.text().await.unwrap_or_default()))
}

/// `draft` belongs to the section around this form, so it outlives a rebuilt form.
#[component]
pub fn AudioOverrideForm(node_id: String, feed: PipelineNodeFeed, draft: Draft<AudioOverrideTexts>) -> impl IntoView {
    let save_error: RwSignal<Option<String>> = RwSignal::new(None);
    let is_saving = RwSignal::new(false);
    let was_saved = RwSignal::new(false);
    // Errors show once another field was entered or a save tried, not while "-3" is being typed.
    let show_errors = RwSignal::new(false);
    let is_rust = feed.is_rust;

    let change = move |edit: &dyn Fn(&mut AudioOverrideTexts)| {
        let mut texts = draft.get_untracked();
        edit(&mut texts);
        was_saved.set(false);
        draft.change(texts);
    };
    let left_field = Callback::new(move |()| show_errors.set(true));
    let cutoff = move |label: &'static str, read: fn(&AudioOverrideTexts) -> String, write: fn(&mut AudioOverrideTexts, String)| {
        let text = Signal::derive(move || read(&draft.get()));
        view! {
            <NumberInput
                label=label
                rules=CUTOFF_HZ
                class="mic-input"
                text=text
                on_text=Callback::new(move |typed: String| change(&|texts| write(texts, typed.clone())))
                error=Signal::derive(move || show_errors.get().then(|| CUTOFF_HZ.parse(&text.get()).err()).flatten())
                on_left=left_field
            />
        }
    };

    let save = move |_| {
        was_saved.set(false);
        save_error.set(None);
        show_errors.set(true);
        let sent = draft.get_untracked();
        let body = match sent.request_body() {
            Ok(body) => body,
            Err(problem) => return save_error.set(Some(not_saved(&[problem]))),
        };
        is_saving.set(true);
        let node_id = node_id.clone();
        spawn_local(async move {
            match patch_audio_override(&node_id, &body).await {
                Ok(()) => {
                    // The stored values first, or the old ones would show again until the next poll.
                    feed.refresh(node_id).await;
                    draft.saved(&sent);
                    let _ = was_saved.try_set(true);
                }
                Err(reason) => {
                    let _ = save_error.try_set(Some(not_saved(&[reason])));
                }
            }
            let _ = is_saving.try_set(false);
        });
    };

    let mic_count = Memo::new(move |_| draft.get().mic_gains_db.len());
    let mic_row = move |index: usize| {
        let mic = Memo::new(move |_| feed.node.with(|node| node.as_ref().and_then(|node| node.mics.get(index).cloned())));
        let label = move || {
            mic.with(|mic| mic.as_ref().map(|mic| mic.label.clone())).unwrap_or_else(|| format!("Mic {}", index + 1))
        };
        let gain = Signal::derive(move || draft.get().mic_gains_db.get(index).cloned().unwrap_or_default());
        view! {
            <div class="mic-table-row">
                <span class="mic-label">{label}</span>
                <NumberInput
                    label=format!("Mic {} gain (dB)", index + 1)
                    rules=GAIN_DB
                    class="mic-input"
                    text=gain
                    on_text=Callback::new(move |typed: String| change(&|texts| {
                        if let Some(gain) = texts.mic_gains_db.get_mut(index) {
                            *gain = typed.clone();
                        }
                    }))
                    error=Signal::derive(move || show_errors.get().then(|| GAIN_DB.parse(&gain.get()).err()).flatten())
                    on_left=left_field
                />
                {move || match mic.get().map(|mic| mic.rms_recent).filter(|samples| !samples.is_empty()) {
                    Some(samples) => view! {
                        <div class="mic-rms-cell">
                            <StripChart samples=samples.clone() width=68.0 height=16.0 />
                            <RmsMeter samples=samples label="RMS" />
                        </div>
                    }.into_any(),
                    None => view! { <span class="muted">"—"</span> }.into_any(),
                }}
            </div>
        }
    };

    view! {
        <div style="margin-top:0.75rem">
            <div class="pipeline-section-label">
                "Mic Settings"
                {move || is_rust.get().then(|| view! {
                    <span class="muted" style="font-size:0.75rem;margin-left:0.5rem">
                        "(live — forwarded to Rust sidecar)"
                    </span>
                })}
            </div>

            <div class="mic-table">
                <div class="mic-table-row mic-table-header">
                    <span>"Mic"</span>
                    <span>"Gain (dB)"</span>
                    <span>"RMS / recent"</span>
                </div>
                {move || (0..mic_count.get()).map(mic_row).collect_view()}
            </div>

            <div class="mic-table mic-shared-row" style="margin-top:0.5rem">
                <div class="mic-table-row" style="grid-template-columns:max-content 1fr 1fr 1fr">
                    <span class="mic-label muted" style="font-size:0.8rem">"all mics"</span>
                    {cutoff("HP (Hz)", |texts| texts.hp_hz.clone(), |texts, typed| texts.hp_hz = typed)}
                    {cutoff("LP (Hz)", |texts| texts.lp_hz.clone(), |texts, typed| texts.lp_hz = typed)}
                    <select
                        class="mic-input"
                        aria-label="Smoothing"
                        on:change=move |event| {
                            let picked = event_target_value(&event);
                            change(&|texts| texts.smoothing = picked.clone());
                        }
                    >
                        {SMOOTHING_OPTIONS.map(|option| view! {
                            <option value=option selected=move || draft.get().smoothing == option>{option}</option>
                        }).into_iter().collect_view()}
                    </select>
                </div>
                <div class="mic-table-row mic-table-header" style="grid-template-columns:max-content 1fr 1fr 1fr">
                    <span></span>
                    <span>"HP (Hz, 0 = off)"</span>
                    <span>"LP (Hz, 0 = off)"</span>
                    <span>"Smoothing"</span>
                </div>
            </div>

            <StageChainEditor draft=draft change=Callback::new(move |texts| {
                was_saved.set(false);
                draft.change(texts);
            }) />

            <div class="pipeline-save-row">
                <button class="btn-primary" disabled=move || is_saving.get() on:click=save>
                    {move || if is_saving.get() { "Saving…" } else { "Save" }}
                </button>
                <span class="muted" style="font-size:0.8rem">
                    {move || if is_rust.get() {
                        "Applies live via the Rust sidecar and remains persisted in server settings."
                    } else {
                        "Applies live to the Python ingest pipeline and remains persisted in server settings."
                    }}
                </span>
                {move || draft.is_changed().then(|| view! {
                    <span class="muted" style="font-size:0.8rem">"Unsaved changes"</span>
                })}
                {move || was_saved.get().then(|| view! {
                    <span style="color:var(--mmp-sys-color-ok);font-size:0.8rem">"Saved"</span>
                })}
                {move || save_error.get().map(|problem| view! { <span class="daily-error" role="alert">{problem}</span> })}
            </div>
        </div>
    }
}

#[component]
fn StageChainEditor(draft: Draft<AudioOverrideTexts>, change: Callback<AudioOverrideTexts>) -> impl IntoView {
    let is_stage_mode = Memo::new(move |_| draft.get().stage_mode);
    let pick_mode = move |event| {
        let mut texts = draft.get_untracked();
        texts.stage_mode = event_target_value(&event) == "stages";
        if texts.stage_mode && matches!(texts.stage_json.trim(), "" | "[]") {
            texts.stage_json = default_stage_json();
        }
        change.run(texts);
    };
    let type_json = move |event| {
        let mut texts = draft.get_untracked();
        texts.stage_json = event_target_value(&event);
        change.run(texts);
    };
    view! {
        <div style="margin-top:0.75rem">
            <div class="pipeline-section-label">"DSP Override Mode"</div>
            <div class="pipeline-mode-row">
                <select class="mic-input" aria-label="DSP override mode" on:change=pick_mode>
                    <option value="legacy" selected=move || !is_stage_mode.get()>"Legacy filters"</option>
                    <option value="stages" selected=move || is_stage_mode.get()>"Stage chain"</option>
                </select>
                <span class="muted" style="font-size:0.8rem">
                    "Legacy mode sends gain/HP/LP/smoothing and explicitly clears any stored stage chain on save."
                </span>
            </div>
            {move || if is_stage_mode.get() {
                view! {
                    <div class="pipeline-stage-editor">
                        <textarea
                            class="mic-input pipeline-stage-json"
                            aria-label="Stage chain JSON"
                            prop:value=move || draft.get().stage_json
                            on:input=type_json
                            placeholder="[{\"type\":\"gain\",\"db\":0.0}]"
                        />
                        <p class="muted" style="font-size:0.8rem">
                            "Accepted stages: gain, highpass, lowpass, bandpass, dc_block, passthrough. Save sends this JSON array directly to the canonical backend validator."
                        </p>
                    </div>
                }.into_any()
            } else {
                view! {
                    <p class="muted" style="font-size:0.8rem;margin-top:0.4rem">
                        "Stage mode is off. Save writes only the legacy per-node filter fields."
                    </p>
                }.into_any()
            }}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::super::audio_pipeline::{MicData, NodeAudioOverride};
    use super::*;

    fn sample_node(audio_override: Option<NodeAudioOverride>) -> PipelineNode {
        PipelineNode {
            node_id: "node-1".into(),
            mics: vec![MicData {
                label: "CH0".into(),
                gain_db: 3.0,
                hp_hz: 120.0,
                lp_hz: 8_000.0,
                smoothing: "ema_50ms".into(),
                rms_recent: Vec::new(),
            }],
            audio_override,
            ..Default::default()
        }
    }

    fn sample_texts(stage_mode: bool, stage_json: &str) -> AudioOverrideTexts {
        AudioOverrideTexts {
            mic_gains_db: vec!["2.5".into()],
            hp_hz: "90".into(),
            lp_hz: "7500".into(),
            smoothing: "ema_200ms".into(),
            stage_mode,
            stage_json: stage_json.into(),
        }
    }

    #[test]
    fn a_stored_stage_chain_is_shown_with_the_reported_filters() {
        let texts = AudioOverrideTexts::from_node(&sample_node(Some(NodeAudioOverride {
            stages: Some(vec![json!({"type": "gain", "db": 6.0})]),
            ..Default::default()
        })));
        assert!(texts.stage_mode);
        assert!(texts.stage_json.contains("\"type\": \"gain\""));
        assert_eq!((texts.hp_hz.as_str(), texts.lp_hz.as_str()), ("120", "8000"));
    }

    #[test]
    fn stored_gains_replace_reported_ones_and_may_be_more() {
        let texts = AudioOverrideTexts::from_node(&sample_node(Some(NodeAudioOverride {
            mic_gains_db: Some(vec![1.5, -2.0]),
            ..Default::default()
        })));
        assert_eq!(texts.mic_gains_db, ["1.5", "-2"]);
    }

    #[test]
    fn legacy_mode_sends_the_numbers_and_clears_the_stages() {
        assert_eq!(
            sample_texts(false, &default_stage_json()).request_body().unwrap(),
            json!({
                "mic_gains_db": [2.5],
                "hp_hz": 90,
                "lp_hz": 7500,
                "smoothing": "ema_200ms",
                "stages": [],
            })
        );
    }

    #[test]
    fn a_cleared_filter_is_a_problem_and_zero_is_off() {
        let mut texts = sample_texts(false, "[]");
        texts.hp_hz = String::new();
        texts.mic_gains_db = vec!["-".into()];
        let problem = texts.request_body().unwrap_err();
        assert!(problem.contains("HP (Hz): enter a number") && problem.contains("Mic 1 gain: is not a number"));
        texts.hp_hz = "0".into();
        texts.mic_gains_db = vec!["-0.5".into()];
        let body = texts.request_body().unwrap();
        assert_eq!((&body["hp_hz"], &body["mic_gains_db"][0]), (&json!(0), &json!(-0.5)));
    }

    #[test]
    fn stage_mode_sends_the_typed_chain_only() {
        let body = sample_texts(true, r#"[{"type":"highpass","cutoff_hz":120.0}]"#).request_body().unwrap();
        assert_eq!(body, json!({"stages": [{"type": "highpass", "cutoff_hz": 120.0}]}));
        let problem = sample_texts(true, r#"{"type":"gain"}"#).request_body().unwrap_err();
        assert!(problem.contains("JSON array"));
    }
}
