//! Add Node wizard: three branches — Audio/Sensor (ingest + live first-report
//! watch), Camera/PTZ (connect form → operator registration), and a
//! disabled Scan & Pair placeholder.

use super::camera_height::{with_height_above_ground, HEIGHT_ABOVE_GROUND_LABEL, HEIGHT_ABOVE_GROUND_RULES};
use crate::api::{readable_refusal_without_secrets, register_node};
use crate::components::draft::{values_to_send, NumberDraft};
use crate::components::encoded_link::EncodedLink;
use crate::components::number_field::NumberField;
use crate::components::number_rules::{json_number, NumberRules};
use crate::state::NodeStatus;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::{json, Value};
use std::collections::HashSet;

// Limits of the server's `GeoPoint` and `NodeOrientation`.
const LATITUDE: NumberRules = NumberRules::required().between(-90.0, 90.0);
const LONGITUDE: NumberRules = NumberRules::required().between(-180.0, 180.0);
const YAW: NumberRules = NumberRules::required().between(-360.0, 360.0);
const PITCH: NumberRules = NumberRules::required().between(-90.0, 90.0);
const PORT: NumberRules = NumberRules::required().whole().between(1.0, 65_535.0);

/// What is typed that is not a number.
#[derive(Clone, Debug, Default)]
struct CameraConnection {
    id: String,
    /// `transport.driver`; empty means the server default (ONVIF).
    driver: String,
    host: String,
    username: String,
    password: String,
    rtsp_url: String,
}

impl CameraConnection {
    /// Never to be repeated in a message. An RTSP address often holds the password.
    fn secrets(&self) -> Vec<String> {
        let rtsp_url = self.rtsp_url.trim();
        let rtsp_password = rtsp_url
            .split_once("://")
            .and_then(|(_, rest)| rest.rsplit_once('@'))
            .and_then(|(login, _)| login.split_once(':'))
            .map(|(_, password)| password.to_string())
            .unwrap_or_default();
        vec![self.password.clone(), rtsp_url.to_string(), rtsp_password]
    }
}

#[derive(Clone, Copy)]
struct CameraNumbers {
    port: NumberDraft,
    lat: NumberDraft,
    lon: NumberDraft,
    alt_m: NumberDraft,
    height_above_ground_m: NumberDraft,
    yaw_deg: NumberDraft,
    pitch_deg: NumberDraft,
}

impl CameraNumbers {
    /// Port and heading start with the values that used to be filled in unseen.
    fn new() -> Self {
        Self {
            port: NumberDraft::starting_with("Port", PORT, "80"),
            lat: NumberDraft::starting_with("Latitude", LATITUDE, ""),
            lon: NumberDraft::starting_with("Longitude", LONGITUDE, ""),
            alt_m: NumberDraft::starting_with("Camera altitude above sea level (m)", NumberRules::required(), ""),
            height_above_ground_m: NumberDraft::starting_with(
                HEIGHT_ABOVE_GROUND_LABEL,
                HEIGHT_ABOVE_GROUND_RULES,
                "",
            ),
            yaw_deg: NumberDraft::starting_with("Home yaw", YAW, "0"),
            pitch_deg: NumberDraft::starting_with("Home pitch", PITCH, "0"),
        }
    }
}

fn build_camera_payload(form: &CameraConnection, numbers: CameraNumbers) -> Result<Value, String> {
    if form.id.trim().is_empty() {
        return Err("Camera ID is required".to_string());
    }
    if form.host.trim().is_empty() {
        return Err("Host/IP is required".to_string());
    }
    let values = values_to_send([
        numbers.port,
        numbers.lat,
        numbers.lon,
        numbers.alt_m,
        numbers.height_above_ground_m,
        numbers.yaw_deg,
        numbers.pitch_deg,
    ])?;
    let [Some(port), Some(lat), Some(lon), Some(alt_m), Some(height_m), Some(yaw_deg), Some(pitch_deg)] = values
    else {
        return Err("Fill in every number".to_string());
    };
    let mut transport = json!({
        "host": form.host.trim(),
        "port": json_number(port),
        "username": form.username.trim(),
        "password": form.password,
    });
    if !form.driver.is_empty() {
        transport["driver"] = Value::String(form.driver.clone());
    }
    if !form.rtsp_url.trim().is_empty() {
        transport["rtsp_url"] = Value::String(form.rtsp_url.trim().to_string());
    }
    Ok(json!({
        "id": form.id.trim(),
        "node_type": "point",
        "position_geo": { "lat": json_number(lat), "lon": json_number(lon), "alt_m": json_number(alt_m) },
        "orientation": { "yaw_deg": json_number(yaw_deg), "pitch_deg": json_number(pitch_deg), "roll_deg": 0 },
        "capabilities": ["ptz_camera"],
        "transport": transport,
        "capability_config": with_height_above_ground(&Value::Null, height_m),
    }))
}

#[component]
pub fn AddNodeWizard(nodes: RwSignal<Vec<NodeStatus>>, on_close: Callback<()>) -> impl IntoView {
    let active_branch = RwSignal::new("audio".to_string());

    view! {
        <div class="node-wizard">
            <div class="node-wizard-cards">
                <WizardCard
                    branch="audio" active_branch=active_branch
                    icon="sensors" title="Audio / Sensor"
                    blurb="Self-registering node (mic array, environment). Point firmware at ingest." />
                <WizardCard
                    branch="camera" active_branch=active_branch
                    icon="videocam" title="Camera / PTZ"
                    blurb="Operator-registered PTZ camera (ONVIF or Reolink). Enter connection details." />
                <div class="node-wizard-card is-disabled" aria-disabled="true">
                    <span class="material-symbols-rounded node-wizard-card-icon" aria-hidden="true">"radar"</span>
                    <div class="node-wizard-card-title">"Scan & Pair"</div>
                    <div class="node-wizard-card-blurb">"Auto-discover nearby nodes."</div>
                    <span class="tone-badge neutral">"Coming soon"</span>
                </div>
            </div>

            <div class="node-wizard-body">
                {move || match active_branch.get().as_str() {
                    "camera" => view! { <CameraBranch nodes=nodes on_close=on_close /> }.into_any(),
                    _ => view! { <AudioBranch nodes=nodes /> }.into_any(),
                }}
            </div>
        </div>
    }
}

#[component]
fn WizardCard(
    branch: &'static str,
    active_branch: RwSignal<String>,
    icon: &'static str,
    title: &'static str,
    blurb: &'static str,
) -> impl IntoView {
    let is_active = move || active_branch.get() == branch;
    view! {
        <button
            class="node-wizard-card"
            class:is-active=is_active
            on:click=move |_| active_branch.set(branch.to_string())
        >
            <span class="material-symbols-rounded node-wizard-card-icon" aria-hidden="true">{icon}</span>
            <div class="node-wizard-card-title">{title}</div>
            <div class="node-wizard-card-blurb">{blurb}</div>
        </button>
    }
}

#[component]
fn AudioBranch(nodes: RwSignal<Vec<NodeStatus>>) -> impl IntoView {
    // Snapshot the node ids already known when this branch mounts, so we can
    // surface any node that reports in *after* the operator started waiting.
    let baseline: HashSet<String> = nodes
        .get_untracked()
        .into_iter()
        .map(|node| node.node_id)
        .collect();

    let new_arrivals = move || {
        nodes
            .get()
            .into_iter()
            .filter(|node| !baseline.contains(&node.node_id))
            .collect::<Vec<_>>()
    };

    view! {
        <div class="node-branch">
            <ol class="node-ingest-steps">
                <li>"Flash / configure the node's firmware with this server's address."</li>
                <li>
                    "It will POST audio frames to the binary ingest endpoint:"
                    <code class="node-ingest-endpoint">"POST /api/v1/ingest/binary"</code>
                </li>
                <li>"The node self-registers on its first frame and appears below."</li>
            </ol>

            <div class="node-waiting">
                {move || {
                    let arrivals = new_arrivals();
                    if arrivals.is_empty() {
                        view! {
                            <div class="node-waiting-idle">
                                <span class="node-waiting-spinner" aria-hidden="true"></span>
                                <span>"Waiting for first report…"</span>
                            </div>
                        }.into_any()
                    } else {
                        view! {
                            <div>
                                <div class="node-waiting-ok">
                                    <span class="material-symbols-rounded" aria-hidden="true">"check_circle"</span>
                                    {format!("{} new node(s) reporting", arrivals.len())}
                                </div>
                                <ul class="node-waiting-list">
                                    {arrivals.into_iter().map(|node| {
                                        let last_seen = node
                                            .last_seen_seconds_ago
                                            .map(|seconds| format!("{seconds:.1}s ago"))
                                            .unwrap_or_else(|| "just now".to_string());
                                        let rms = node
                                            .rms_history
                                            .as_ref()
                                            .and_then(|history| history.last().copied())
                                            .map(|value| format!("RMS {value:.3}"))
                                            .unwrap_or_default();
                                        let href = format!("/settings/nodes/{}", encode_uri_component_pure(&node.node_id));
                                        view! {
                                            <li>
                                                <EncodedLink href=href>{node.node_id.clone()}</EncodedLink>
                                                <span class="muted">{last_seen}</span>
                                                {(!rms.is_empty()).then(|| view! { <span class="muted">{rms}</span> })}
                                            </li>
                                        }
                                    }).collect_view()}
                                </ul>
                            </div>
                        }.into_any()
                    }
                }}
            </div>
        </div>
    }
}

#[component]
fn CameraBranch(nodes: RwSignal<Vec<NodeStatus>>, on_close: Callback<()>) -> impl IntoView {
    let form = RwSignal::new(CameraConnection::default());
    let numbers = CameraNumbers::new();
    let error: RwSignal<Option<String>> = RwSignal::new(None);
    let submitting = RwSignal::new(false);

    let submit = move |_| {
        error.set(None);
        let connection = form.get_untracked();
        let payload = match build_camera_payload(&connection, numbers) {
            Ok(payload) => payload,
            Err(message) => {
                error.set(Some(message));
                return;
            }
        };
        submitting.set(true);
        spawn_local(async move {
            match register_node(payload).await {
                Ok(node) => {
                    nodes.update(|items| {
                        if !items
                            .iter()
                            .any(|existing| existing.node_id == node.node_id)
                        {
                            items.push(node);
                        }
                    });
                    on_close.run(());
                }
                Err(reason) => {
                    let reason = readable_refusal_without_secrets(&reason, &connection.secrets());
                    let _ = error.try_set(Some(format!("Not registered. {reason}")));
                }
            }
            let _ = submitting.try_set(false);
        });
    };

    view! {
        <div class="node-branch">
            <div class="compact-form-grid">
                <label>"Camera ID"<input type="text" prop:value=move || form.get().id on:input=move |ev| form.update(|f| f.id = event_target_value(&ev)) /></label>
                <label>
                    "Camera type"
                    <select prop:value=move || form.get().driver on:change=move |ev| form.update(|f| f.driver = event_target_value(&ev))>
                        <option value="">"ONVIF"</option>
                        <option value="reolink">"Reolink"</option>
                    </select>
                </label>
                <label>"Host / IP"<input type="text" prop:value=move || form.get().host on:input=move |ev| form.update(|f| f.host = event_target_value(&ev)) /></label>
                <label>{numbers.port.label}<NumberField draft=numbers.port /></label>
                <label>"Username"<input type="text" prop:value=move || form.get().username on:input=move |ev| form.update(|f| f.username = event_target_value(&ev)) /></label>
                <label>"Password"<input type="password" prop:value=move || form.get().password on:input=move |ev| form.update(|f| f.password = event_target_value(&ev)) /></label>
                <label>"RTSP URL"<input type="text" prop:value=move || form.get().rtsp_url on:input=move |ev| form.update(|f| f.rtsp_url = event_target_value(&ev)) /></label>
                <label>{numbers.lat.label}<NumberField draft=numbers.lat /></label>
                <label>{numbers.lon.label}<NumberField draft=numbers.lon /></label>
                <label>{numbers.alt_m.label}<NumberField draft=numbers.alt_m /></label>
                <label>{numbers.height_above_ground_m.label}<NumberField draft=numbers.height_above_ground_m /></label>
                <label>{numbers.yaw_deg.label}<NumberField draft=numbers.yaw_deg /></label>
                <label>{numbers.pitch_deg.label}<NumberField draft=numbers.pitch_deg /></label>
            </div>
            <div class="node-form-actions">
                <button class="btn-primary" disabled=move || submitting.get() on:click=submit>
                    {move || if submitting.get() { "Registering…" } else { "Register Camera" }}
                </button>
                {move || error.get().map(|message| view! { <span class="daily-error" role="alert">{message}</span> })}
            </div>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn connection() -> CameraConnection {
        CameraConnection {
            id: "cam".into(),
            host: "192.0.2.1".into(),
            password: "hunter2".into(),
            ..Default::default()
        }
    }

    fn numbers(texts: [&str; 4]) -> CameraNumbers {
        let numbers = CameraNumbers::new();
        let drafts = [numbers.lat, numbers.lon, numbers.alt_m, numbers.height_above_ground_m];
        for (draft, text) in drafts.into_iter().zip(texts) {
            draft.text().change(text.to_string());
        }
        numbers
    }

    #[test]
    fn a_camera_is_registered_with_the_typed_numbers() {
        Owner::new().with(|| {
            let payload = build_camera_payload(&connection(), numbers(["41.80", "-0.5", "0", "2.5"])).unwrap();
            assert_eq!(payload["position_geo"].to_string(), r#"{"alt_m":0,"lat":41.8,"lon":-0.5}"#);
            assert_eq!(payload["capability_config"]["ptz_camera"]["height_above_ground_m"], 2.5);
            assert_eq!(payload["transport"]["port"], 80);
        });
    }

    #[test]
    fn a_blank_or_broken_number_is_named_and_the_password_is_not() {
        Owner::new().with(|| {
            for (broken, label) in [
                (["", "-93", "260", "2.5"], "Latitude"),
                (["45", "-", "260", "2.5"], "Longitude"),
                (["45", "-93", "1e999", "2.5"], "altitude"),
                (["45", "-93", "260", "abc"], "height above ground"),
                (["95", "-93", "260", "2.5"], "between -90 and 90"),
            ] {
                let problem = build_camera_payload(&connection(), numbers(broken)).unwrap_err();
                assert!(problem.contains(label) && !problem.contains("hunter2"), "{problem}");
            }
            let cleared = numbers(["45", "-93", "260", "2.5"]);
            cleared.yaw_deg.text().change(String::new());
            assert!(build_camera_payload(&connection(), cleared).unwrap_err().contains("Home yaw"));
        });
    }
}
