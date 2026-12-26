//! Read-only metadata panel: event, audio quality and classifier hits.

use super::detection_record::{review_state_class, Detection, LabelHit};
use leptos::prelude::*;

fn fmt_ts_ns(ns: i64) -> String {
    let ms = (ns as f64) / 1e6;
    let d = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(ms));
    d.to_iso_string().as_string().unwrap_or_default()
}

#[component]
pub(super) fn DetectionMetaPanel(detection: RwSignal<Option<Detection>>) -> impl IntoView {
    view! {
        <aside class="audio-meta">
            {move || match detection.get() {
                None => view! { <div class="muted">"Loading detection..."</div> }.into_any(),
                Some(d) => {
                    let ts = fmt_ts_ns(d.timestamp_ns);
                    let node = d.node_id.clone().unwrap_or_else(|| "-".into());
                    let primary = d.label.clone().unwrap_or_else(|| "-".into());
                    let primary_conf = d.label_confidence
                        .map(|c| format!("{:.1}%", c * 100.0))
                        .unwrap_or_default();
                    let hits: Vec<LabelHit> = if !d.label_hits.is_empty() {
                        d.label_hits.clone()
                    } else {
                        d.classification_label_hits.clone().unwrap_or_default()
                    };
                    let audio_quality = d.feature_summary.as_ref().and_then(|f| f.audio_quality.clone());
                    view! {
                        <h3>"Metadata"</h3>
                        <dl class="audio-meta-dl">
                            <dt>"Event"</dt><dd><code>{d.event_id.clone()}</code></dd>
                            <dt>"Timestamp"</dt><dd>{ts}</dd>
                            <dt>"Node"</dt><dd>{node}</dd>
                            <dt>"Primary label"</dt><dd>{primary} " " <span class="muted">{primary_conf}</span></dd>
                            <dt>"Review"</dt><dd>
                                <span class=review_state_class(d.review_state.as_deref().unwrap_or("unreviewed"))>
                                    {d.review_state.clone().unwrap_or_else(|| "unreviewed".to_string())}
                                </span>
                            </dd>
                        </dl>
                        {audio_quality.map(|q| {
                            let missing = q.missing_ratio.unwrap_or(0.0);
                            let gap_ms = q.max_gap_seconds.unwrap_or(0.0) * 1000.0;
                            let status = if q.degraded.unwrap_or(false) {
                                "Degraded"
                            } else if q.warning.unwrap_or(false) || missing > 0.0 || gap_ms > 0.0 {
                                "Warning"
                            } else {
                                "Clean"
                            };
                            let source = q.source_window_type.unwrap_or_else(|| "-".into());
                            view! {
                                <h3>"Audio quality"</h3>
                                <dl class="audio-meta-dl">
                                    <dt>"Status"</dt><dd>{status}</dd>
                                    <dt>"Missing"</dt><dd>{format!("{:.1}%", missing * 100.0)}</dd>
                                    <dt>"Max gap"</dt><dd>{format!("{:.0} ms", gap_ms)}</dd>
                                    <dt>"Window"</dt><dd>{source}</dd>
                                </dl>
                            }
                        })}
                        <h3>"Classifier hits"</h3>
                        {if hits.is_empty() {
                            view! { <p class="muted">"No additional hits."</p> }.into_any()
                        } else {
                            view! {
                                <ul class="audio-hits">
                                    {hits.into_iter().map(|h| {
                                        let bar_pct = (h.confidence.clamp(0.0, 1.0) * 100.0) as u32;
                                        view! {
                                            <li>
                                                <div class="audio-hit-row">
                                                    <span class="audio-hit-label">{h.label.clone()}</span>
                                                    <span class="audio-hit-conf">{format!("{:.1}%", h.confidence * 100.0)}</span>
                                                </div>
                                                <div class="tqi-bar"><div class="tqi-bar-fill" style=format!("width:{bar_pct}%")></div></div>
                                                {h.source.clone().map(|s| view! { <span class="muted" style="font-size:11px">{s}</span> })}
                                            </li>
                                        }
                                    }).collect_view()}
                                </ul>
                            }.into_any()
                        }}
                    }.into_any()
                }
            }}
        </aside>
    }
}
