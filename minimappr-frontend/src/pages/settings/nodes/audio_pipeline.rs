//! Live audio pipeline of one node, a section of the node detail view: its row of
//! `GET /api/v1/pipeline/nodes`, polled. The settings form in it is `audio_override_form`,
//! which stays mounted while the numbers around it change.

use super::audio_override_form::{AudioOverrideForm, AudioOverrideTexts};
use crate::components::draft::Draft;
use crate::components::meter::RmsMeter;
use crate::components::strip_chart::StripChart;
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Deserialize;
use std::time::Duration;

const LIVE_REFRESH_INTERVAL: Duration = Duration::from_millis(1_500);

// ---------------------------------------------------------------------------
// API response types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Default, PartialEq)]
pub struct PipelineStage {
    #[serde(default)]
    name: String,
    #[serde(default)]
    count_in: u64,
    #[serde(default)]
    count_out: u64,
    #[serde(default)]
    drops: u64,
    #[serde(default)]
    queue_depth: u64,
    #[serde(default)]
    queue_max: u64,
    #[serde(default)]
    lag_s: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Default, PartialEq)]
pub struct MicData {
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub hp_hz: f64,
    #[serde(default)]
    pub lp_hz: f64,
    #[serde(default)]
    pub smoothing: String,
    #[serde(default)]
    pub rms_recent: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Default, PartialEq)]
pub struct NodeAudioOverride {
    #[serde(default)]
    pub mic_gains_db: Option<Vec<f64>>,
    #[serde(default)]
    pub hp_hz: Option<f64>,
    #[serde(default)]
    pub lp_hz: Option<f64>,
    #[serde(default)]
    pub smoothing: Option<String>,
    #[serde(default)]
    pub stages: Option<Vec<serde_json::Value>>,
}

#[derive(Clone, Debug, Deserialize, Default, PartialEq)]
pub struct PipelineNode {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub mics: Vec<MicData>,
    #[serde(default)]
    pub stages: Vec<PipelineStage>,
    #[serde(default)]
    pub audio_override: Option<NodeAudioOverride>,
    #[serde(default)]
    pub frame_gaps: u64,
    #[serde(default)]
    pub zero_padded_degraded: u64,
    #[serde(default)]
    pub last_frame_ns: Option<i64>,
    #[serde(default)]
    pub sample_rate_hz: Option<u32>,
    #[serde(default)]
    pub audio_status: String,
}

#[derive(Clone, Debug, Deserialize, Default, PartialEq)]
struct PipelineNodesResp {
    #[serde(default)]
    active_pipeline: String,
    #[serde(default)]
    nodes: Vec<PipelineNode>,
    #[serde(default)]
    pipeline_seconds_behind_realtime: Option<f64>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fmt_lag(lag_s: Option<f64>) -> String {
    match lag_s {
        Some(s) if s >= 60.0 => format!("{:.1}min", s / 60.0),
        Some(s) if s >= 0.005 => format!("{s:.2}s"),
        // < 5 ms or None: stage has nothing queued or in-flight (= caught up).
        _ => "live".into(),
    }
}

fn stage_chip_class(lag_s: Option<f64>, drops: u64) -> &'static str {
    if drops > 0 {
        return "pipeline-stage-chip warn";
    }
    match lag_s {
        Some(s) if s >= 2.0 => "pipeline-stage-chip danger",
        Some(s) if s >= 0.5 => "pipeline-stage-chip warn",
        _ => "pipeline-stage-chip ok",
    }
}

fn fmt_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn audio_status_chip(status: &str) -> &'static str {
    match status {
        "recent" => "health-chip online",
        "stale" => "health-chip degraded",
        // Only `no_audio` is a real failure. `external_ingest_process` means the
        // audio buffer lives in a separate ingest process, so this view cannot
        // measure freshness — that is unknown, not offline.
        "no_audio" => "health-chip offline",
        "external_ingest_process" => "health-chip unknown",
        _ => "health-chip unknown",
    }
}

fn age_text(last_frame_ns: Option<i64>) -> Option<String> {
    let ns = last_frame_ns?;
    let now_ns = (js_sys::Date::now() * 1_000_000.0) as i64;
    let age_s = ((now_ns - ns) as f64 / 1_000_000_000.0).max(0.0);
    Some(if age_s < 60.0 {
        format!("{age_s:.0}s ago")
    } else if age_s < 3600.0 {
        format!("{:.0}m ago", age_s / 60.0)
    } else {
        format!("{:.1}h ago", age_s / 3600.0)
    })
}

// ---------------------------------------------------------------------------
// The polled row
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct PipelineNodeFeed {
    /// `None` before the first answer and while the server does not list the node.
    pub node: RwSignal<Option<PipelineNode>>,
    pub is_rust: RwSignal<bool>,
    is_loaded: RwSignal<bool>,
    load_error: RwSignal<Option<String>>,
}

async fn fetch_pipeline_nodes() -> Result<PipelineNodesResp, String> {
    let answer = Request::get("/api/v1/pipeline/nodes").send().await.map_err(|error| error.to_string())?;
    if !answer.ok() {
        return Err(format!("HTTP {}", answer.status()));
    }
    answer.json().await.map_err(|error| format!("unreadable answer: {error}"))
}

impl PipelineNodeFeed {
    fn new() -> Self {
        Self {
            node: RwSignal::new(None),
            is_rust: RwSignal::new(false),
            is_loaded: RwSignal::new(false),
            load_error: RwSignal::new(None),
        }
    }

    pub async fn refresh(self, node_id: String) {
        let outcome = fetch_pipeline_nodes().await;
        if self.node.is_disposed() {
            return; // The page was left.
        }
        match outcome {
            Ok(answer) => {
                self.is_rust.set(answer.active_pipeline == "rust");
                self.node.set(answer.nodes.into_iter().find(|node| node.node_id == node_id));
                self.is_loaded.set(true);
                self.load_error.set(None);
            }
            Err(reason) => self.load_error.set(Some(format!("Could not load the audio pipeline: {reason}"))),
        }
    }

    /// A part of the row that is shown, so that a view reruns only when that part changed.
    fn part<T>(self, read: impl Fn(&PipelineNode) -> T + Send + Sync + 'static) -> Memo<T>
    where
        T: Default + PartialEq + Send + Sync + 'static,
    {
        Memo::new(move |_| self.node.with(|node| node.as_ref().map(&read).unwrap_or_default()))
    }
}

#[component]
pub fn AudioPipelineSection(node_id: String) -> impl IntoView {
    let feed = PipelineNodeFeed::new();
    let id = StoredValue::new(node_id);
    let refresh = move || {
        // None: a tick that was due when the page was left.
        if let Some(node_id) = id.try_get_value() {
            spawn_local(feed.refresh(node_id));
        }
    };
    refresh();
    if let Ok(timer) = set_interval_with_handle(refresh, LIVE_REFRESH_INTERVAL) {
        on_cleanup(move || timer.clear());
    }
    let is_listed = Memo::new(move |_| feed.node.with(Option::is_some));
    let draft = Draft::of(feed.part(AudioOverrideTexts::from_node));

    view! {
        <div>
            {move || feed.load_error.get().map(|problem| view! { <span class="daily-error" role="alert">{problem}</span> })}
            {move || if is_listed.get() {
                view! {
                    <div class="pipeline-node-card">
                        <LivePipelineStatus feed=feed />
                        <AudioOverrideForm node_id=id.get_value() feed=feed draft=draft />
                        <FrameLossFooter feed=feed />
                    </div>
                }.into_any()
            } else if feed.is_loaded.get() {
                view! {
                    <p class="muted">"No audio frames received from this node yet. Settings appear once its first ingest frame lands."</p>
                }.into_any()
            } else {
                feed.load_error.get().is_none().then(|| view! { <p class="muted">"Loading…"</p> }).into_any()
            }}
        </div>
    }
}

#[component]
fn FrameLossFooter(feed: PipelineNodeFeed) -> impl IntoView {
    let losses = feed.part(|node| (node.frame_gaps, node.zero_padded_degraded));
    view! {
        <div class="pipeline-node-footer muted">
            {move || {
                let (frame_gaps, zero_padded) = losses.get();
                view! {
                    {(frame_gaps > 0).then(|| view! { <span>{format!("⚠ {frame_gaps} frame gaps")}</span> })}
                    {(zero_padded > 0).then(|| view! { <span>{format!("{zero_padded} zero-padded")}</span> })}
                }
            }}
        </div>
    }
}

/// Rebuilt with every poll; nothing in it takes input.
#[component]
fn LivePipelineStatus(feed: PipelineNodeFeed) -> impl IntoView {
    move || feed.node.get().map(live_status_view)
}

fn live_status_view(node: PipelineNode) -> impl IntoView {
    let PipelineNode { mics, stages, audio_status, sample_rate_hz, last_frame_ns, .. } = node;
    let age = age_text(last_frame_ns);
    let rms_all: Vec<f64> = mics.first().map(|mic| mic.rms_recent.clone()).unwrap_or_default();
    let has_rms_all = !rms_all.is_empty();
    view! {
            <div class="pipeline-chain-flow" aria-label="Audio pipeline flow">
                <div class="pipeline-chain-node">
                    <span class="material-symbols-rounded" aria-hidden="true">"mic"</span>
                    <strong>{format!("{} mic(s)", mics.len())}</strong>
                    <span class="muted">{sample_rate_hz.map(|sr| format!("{sr} Hz")).unwrap_or_else(|| "sample rate unknown".to_string())}</span>
                </div>
                <div class="pipeline-chain-edge"></div>
                <div class="pipeline-chain-node">
                    <span class="material-symbols-rounded" aria-hidden="true">"memory"</span>
                    <strong>{format!("{} stage(s)", stages.len())}</strong>
                    <span class=if stages.iter().any(|stage| stage.drops > 0) { "pipeline-chain-warn" } else { "muted" }>
                        {format!("{} drops", fmt_count(stages.iter().map(|stage| stage.drops).sum()))}
                    </span>
                </div>
                <div class="pipeline-chain-edge"></div>
                <div class="pipeline-chain-node">
                    <span class="material-symbols-rounded" aria-hidden="true">"output"</span>
                    <strong>"Output"</strong>
                    <span>{fmt_lag(stages.iter().filter_map(|stage| stage.lag_s).max_by(|a, b| a.total_cmp(b)))}</span>
                </div>
                <span class=audio_status_chip(&audio_status) style="margin-left:auto">{audio_status.clone()}</span>
                {age.map(|t| view! { <span class="muted" style="font-size:0.8rem">{t}</span> })}
            </div>

            // Stage chips
            <div class="pipeline-stage-row">
                {stages.into_iter().map(|s| {
                    let chip_cls = stage_chip_class(s.lag_s, s.drops);
                    let lag_str = fmt_lag(s.lag_s);
                    let drops = s.drops;
                    let q_str = if s.queue_max > 0 { format!(" {}/{}", s.queue_depth, s.queue_max) } else { String::new() };
                    let title = format!("in:{} out:{} drops:{}", fmt_count(s.count_in), fmt_count(s.count_out), fmt_count(drops));
                    view! {
                        <div class=chip_cls title=title>
                            <span class="pipeline-stage-name">{s.name}</span>
                            <span class="pipeline-stage-lag">{lag_str}</span>
                            {(!q_str.is_empty()).then(|| view! {
                                <span class="pipeline-stage-queue muted">{q_str}</span>
                            })}
                            {(drops > 0).then(|| view! {
                                <span class="pipeline-stage-drops">{format!("▼{}", fmt_count(drops))}</span>
                            })}
                        </div>
                    }
                }).collect_view()}
            </div>

            // RMS sparkline (aggregate) + quiet label when audio is healthy but low-amplitude
            {has_rms_all.then(|| {
                let rms_max = rms_all.iter().cloned().fold(0.0_f64, f64::max);
                let is_quiet = audio_status == "recent" && rms_max < 0.01;
                view! {
                    <div class="pipeline-rms-summary">
                        <StripChart samples=rms_all.clone() width=120.0 height=24.0 />
                        <RmsMeter samples=rms_all.clone() label="Aggregate RMS" />
                        {is_quiet.then(|| view! {
                            <span class="muted" style="font-size:0.75rem">"audio quiet"</span>
                        })}
                    </div>
                }
            })}
    }
}
