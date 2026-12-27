//! Home Assistant MQTT bridge configuration form.
//!
//! Reads come from the nested `hass` block of the config snapshot; writes go out
//! as flat `hass_*` keys via `PATCH /api/v1/config` (matching the `federation`
//! pattern on the backend). Stored secrets arrive redacted and are sent only when
//! retyped, like every other field.

use crate::components::draft::Draft;
use crate::components::form_row::FormRow;
use crate::components::number_field::NumberField;
use crate::components::number_rules::NumberRules;
use crate::panels::config_form::{ConfigForm, ConfigFormFooter, SecretInput, WhenConfigLoaded};
use leptos::prelude::*;

const PORT: NumberRules = NumberRules::required().whole().between(1.0, 65_535.0);
const AT_LEAST_ONE_SECOND: NumberRules = NumberRules::required().at_least(1.0);
const TRACK_SLOTS: NumberRules = NumberRules::required().whole().between(0.0, 64.0);

fn is_topic_level(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && !trimmed.contains(['+', '#', '/'])
}

/// What the server would refuse for reasons that involve more than one number.
fn form_problem(is_enabled: bool, mqtt_host: &str, topic_levels: [(&str, &str); 3]) -> Option<String> {
    if is_enabled && mqtt_host.trim().is_empty() {
        return Some("Enabling the bridge requires an MQTT broker host".to_string());
    }
    topic_levels
        .into_iter()
        .find(|(_, value)| !is_topic_level(value))
        .map(|(label, _)| format!("{label} must be a single non-empty topic level (no +, #, or /)"))
}

#[component]
pub fn HassForm() -> impl IntoView {
    view! {
        <section class="card integration-card">
            <div class="settings-card-head">
                <div>
                    <h2>"Home Assistant"</h2>
                    <p class="muted">
                        "Publishes zone occupancy, sound levels, node health, and detection/alert events to Home Assistant over MQTT. Discovery is automatic and retained, so there is nothing to configure on the Home Assistant side."
                    </p>
                </div>
            </div>
            <WhenConfigLoaded>
                <HassFields />
            </WhenConfigLoaded>
        </section>
    }
}

#[component]
fn HassFields() -> impl IntoView {
    let form = ConfigForm::new();
    let enabled = form.flag("hass_enabled", |c| c.hass.enabled);
    let base_url = form.text("hass_base_url", |c| c.hass.base_url.clone());
    let token = form.secret("hass_token", |c| c.hass.token.clone());
    let mqtt_host = form.text("hass_mqtt_host", |c| c.hass.mqtt_host.clone());
    let mqtt_port = form.number("hass_mqtt_port", "MQTT port", PORT, |c| c.hass.mqtt_port);
    let mqtt_username = form.text("hass_mqtt_username", |c| c.hass.mqtt_username.clone());
    let mqtt_password = form.secret("hass_mqtt_password", |c| c.hass.mqtt_password.clone());
    let mqtt_client_id = form.text("hass_mqtt_client_id", |c| c.hass.mqtt_client_id.clone());
    let mqtt_tls_enabled = form.flag("hass_mqtt_tls_enabled", |c| c.hass.mqtt_tls_enabled);
    let discovery_prefix = form.text("hass_discovery_prefix", |c| c.hass.discovery_prefix.clone());
    let base_topic = form.text("hass_base_topic", |c| c.hass.base_topic.clone());
    let device_id = form.text("hass_device_id", |c| c.hass.device_id.clone());
    let device_name = form.text("hass_device_name", |c| c.hass.device_name.clone());
    let publish_interval = form.number(
        "hass_publish_interval_seconds",
        "Publish interval (s)",
        AT_LEAST_ONE_SECOND,
        |c| c.hass.publish_interval_seconds,
    );
    let off_delay = form.number(
        "hass_detection_off_delay_seconds",
        "Detection off delay (s)",
        AT_LEAST_ONE_SECOND.whole(),
        |c| c.hass.detection_off_delay_seconds,
    );
    let track_slot_count =
        form.number("hass_track_slot_count", "Track slot count", TRACK_SLOTS, |c| c.hass.track_slot_count);
    let publish_zone_occupancy = form.flag("hass_publish_zone_occupancy", |c| c.hass.publish_zone_occupancy);
    let publish_zone_spl = form.flag("hass_publish_zone_spl", |c| c.hass.publish_zone_spl);
    let publish_detection_classes = form.flag("hass_publish_detection_classes", |c| c.hass.publish_detection_classes);
    let publish_node_status = form.flag("hass_publish_node_status", |c| c.hass.publish_node_status);
    let publish_system_health = form.flag("hass_publish_system_health", |c| c.hass.publish_system_health);
    let publish_events = form.flag("hass_publish_events", |c| c.hass.publish_events);
    let publish_track_slots = form.flag("hass_publish_track_slots", |c| c.hass.publish_track_slots);

    let save = move |()| {
        let problem = form_problem(
            enabled.get_untracked(),
            &mqtt_host.get_untracked(),
            [
                ("Discovery prefix", &discovery_prefix.get_untracked()),
                ("Base topic", &base_topic.get_untracked()),
                ("Device id", &device_id.get_untracked()),
            ],
        );
        match problem {
            Some(problem) => form.refuse(&problem),
            None => form.save(),
        }
    };

    view! {
        <div class="settings-field-rows">
            <FlagRow draft=enabled label="Enable Home Assistant bridge" />
            <TextRow label="MQTT host" draft=mqtt_host placeholder="mqtt.local" />
            <FormRow label="MQTT port"><NumberField draft=mqtt_port class="settings-field-input" /></FormRow>
            <TextRow label="MQTT username" draft=mqtt_username placeholder="Leave blank for an anonymous broker" />
            <FormRow label="MQTT password">
                <SecretInput
                    label="MQTT password"
                    draft=mqtt_password
                    class="settings-field-input"
                    placeholder="Stored server-side; redacted after save"
                />
            </FormRow>
            <TextRow label="MQTT client id" draft=mqtt_client_id />
            <FlagRow draft=mqtt_tls_enabled label="Connect over TLS" />
            <TextRow label="Discovery prefix" draft=discovery_prefix placeholder="homeassistant" />
            <TextRow label="Base topic" draft=base_topic placeholder="minimappr" />
            <TextRow label="Device id" draft=device_id placeholder="minimappr" />
            <TextRow label="Device name" draft=device_name />
            <FormRow label="Publish interval (s)">
                <NumberField draft=publish_interval class="settings-field-input" />
            </FormRow>
            <FormRow label="Detection off delay (s)">
                <NumberField draft=off_delay class="settings-field-input" />
            </FormRow>
            <TextRow
                label="Home Assistant base URL"
                draft=base_url
                input_type="url"
                placeholder="http://homeassistant.local:8123"
            />
            <FormRow label="Long-lived access token">
                <SecretInput
                    label="Long-lived access token"
                    draft=token
                    class="settings-field-input"
                    placeholder="Stored server-side; redacted after save"
                />
            </FormRow>
            <p class="muted">
                "The base URL and access token are used by the not-yet-implemented inbound enrichment client. The MQTT bridge does not read them."
            </p>
        </div>

        <h3>"Published entities"</h3>
        <div class="settings-field-rows">
            <FlagRow draft=publish_zone_occupancy label="Zone occupancy (one binary_sensor per zone)" />
            <FlagRow draft=publish_zone_spl label="Zone sound level (one sensor per zone)" />
            <FlagRow draft=publish_detection_classes label="Detection classes (impulse binary_sensor)" />
            <FlagRow draft=publish_node_status label="Node connectivity (diagnostic binary_sensor)" />
            <FlagRow draft=publish_system_health label="System health and active track count" />
            <FlagRow draft=publish_events label="Detection and alert event entities" />
            <FlagRow draft=publish_track_slots label="Track slots (device_tracker pool)" />
            // A changed count stays visible: Save checks and sends it either way.
            {move || (publish_track_slots.get() || track_slot_count.is_changed()).then(|| view! {
                <FormRow label="Track slot count">
                    <NumberField draft=track_slot_count class="settings-field-input" />
                </FormRow>
                <p class="muted">
                    "Home Assistant keeps every entity id it has ever seen, so tracks map onto a fixed pool of slots rather than one entity per track. Slots fill highest-quality-first and stay with a track for its lifetime."
                </p>
            })}
        </div>
        <ConfigFormFooter form=form on_save=Callback::new(save) />
    }
}

#[component]
fn TextRow(
    label: &'static str,
    draft: Draft<String>,
    #[prop(default = "text")] input_type: &'static str,
    #[prop(optional)] placeholder: &'static str,
) -> impl IntoView {
    view! {
        <FormRow label=label>
            <input
                type=input_type
                class="settings-field-input"
                aria-label=label
                placeholder=placeholder
                prop:value=move || draft.get()
                on:input=move |event| draft.change(event_target_value(&event))
            />
        </FormRow>
    }
}

#[component]
fn FlagRow(draft: Draft<bool>, label: &'static str) -> impl IntoView {
    view! {
        <label class="integration-enabled-toggle">
            <input
                type="checkbox"
                class="settings-field-input"
                prop:checked=move || draft.get()
                on:change=move |event| draft.change(event_target_checked(&event))
            />
            <span>{label}</span>
        </label>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bridge_needs_a_host_and_plain_topic_levels() {
        let topics = [("Discovery prefix", "homeassistant"), ("Base topic", "minimappr"), ("Device id", "yard")];
        assert_eq!(form_problem(true, "mqtt.local", topics), None);
        assert_eq!(form_problem(false, "", topics), None);
        assert!(form_problem(true, " ", topics).unwrap().contains("broker host"));
        let nested = [topics[0], ("Base topic", "a/b"), topics[2]];
        assert!(form_problem(false, "", nested).unwrap().starts_with("Base topic"));
    }
}
