use crate::api::{
    delete_overlay, list_overlays, patch_overlay, readable_refusal, upload_overlay, MapOverlay, MapOverlayUpdate,
};
use crate::components::draft::{not_saved, values_to_send, Draft, NumberDraft};
use crate::components::form_row::FormRow;
use crate::components::number_field::NumberField;
use crate::components::number_rules::NumberRules;
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;
use web_sys::HtmlInputElement;

const OPACITY: NumberRules = NumberRules::required().between(0.0, 1.0);
const NEW_OVERLAY_OPACITY: &str = "0.75";

fn parse_bounds_json(value: &str) -> Result<Vec<Vec<f64>>, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let parsed = serde_json::from_str::<Vec<Vec<f64>>>(trimmed)
        .map_err(|error| format!("The corners on the map are not valid JSON: {error}"))?;
    if parsed.len() != 4 {
        return Err("Bounds must contain four [lat, lon] corners".to_string());
    }
    for corner in &parsed {
        if corner.len() != 2 {
            return Err("Each bounds corner must be [lat, lon]".to_string());
        }
        if !(-90.0..=90.0).contains(&corner[0]) || !(-180.0..=180.0).contains(&corner[1]) {
            return Err("Bounds contain invalid latitude or longitude".to_string());
        }
    }
    Ok(parsed)
}

fn format_bounds(bounds: &[Vec<f64>]) -> String {
    if bounds.is_empty() {
        String::new()
    } else {
        serde_json::to_string(bounds).unwrap_or_default()
    }
}

#[component]
pub fn OverlaysView() -> impl IntoView {
    let overlays: RwSignal<Vec<MapOverlay>> = RwSignal::new(Vec::new());
    let is_loaded = RwSignal::new(false);
    let loading = RwSignal::new(true);
    let uploading = RwSignal::new(false);
    let error: RwSignal<Option<String>> = RwSignal::new(None);
    let notice: RwSignal<Option<String>> = RwSignal::new(None);

    let upload_name = RwSignal::new(String::new());
    let upload_kind = RwSignal::new("image".to_string());
    let upload_opacity = NumberDraft::starting_with("Opacity", OPACITY, NEW_OVERLAY_OPACITY);
    let upload_storey = RwSignal::new(String::new());
    let upload_bounds = RwSignal::new(String::new());
    let upload_file: RwSignal<Option<web_sys::File>> = RwSignal::new(None);

    let reload = move || {
        loading.set(true);
        error.set(None);
        spawn_local(async move {
            match list_overlays().await {
                Ok(items) => {
                    let _ = overlays.try_set(items);
                    let _ = is_loaded.try_set(true);
                }
                Err(reason) => {
                    let problem = format!("Could not load the overlays: {}", readable_refusal(&reason));
                    let _ = error.try_set(Some(problem));
                }
            }
            let _ = loading.try_set(false);
        });
    };
    reload();

    let on_upload = move |_| {
        error.set(None);
        notice.set(None);
        let Some(file) = upload_file.get_untracked() else {
            error.set(Some("Choose an overlay file first".to_string()));
            return;
        };
        let name = upload_name.get_untracked();
        if name.trim().is_empty() {
            error.set(Some("Overlay name is required".to_string()));
            return;
        }
        if let Err(message) = parse_bounds_json(&upload_bounds.get_untracked()) {
            error.set(Some(message));
            return;
        }
        let opacity = match values_to_send([upload_opacity]) {
            Ok([Some(opacity)]) => opacity,
            Ok([None]) => return,
            Err(problem) => return error.set(Some(problem)),
        };
        uploading.set(true);
        let kind = upload_kind.get_untracked();
        let bounds = upload_bounds.get_untracked();
        let storey = upload_storey.get_untracked();
        spawn_local(async move {
            match upload_overlay(file, name.trim(), &kind, &bounds, opacity, &storey).await {
                Ok(overlay) => {
                    overlays.update(|items| items.insert(0, overlay));
                    upload_name.set(String::new());
                    upload_bounds.set(String::new());
                    upload_storey.set(String::new());
                    upload_file.set(None);
                    notice.set(Some("Overlay uploaded".to_string()));
                }
                Err(reason) => error.set(Some(format!("Not uploaded. {}", readable_refusal(&reason)))),
            }
            uploading.set(false);
        });
    };

    view! {
        <div class="settings-page overlays-page">
            <div class="rules-header">
                <div>
                    <h2 style="margin:0">"Map Overlays"</h2>
                    <p class="muted" style="font-size:0.85rem">
                        "Import floorplans, site rasters, SVGs, or GeoJSON to show on the live map."
                    </p>
                </div>
                <button class="btn-sm" disabled=move || loading.get() on:click=move |_| reload()>
                    "Reload"
                </button>
            </div>

            <section class="diag-card overlay-upload-card">
                <div class="pipeline-section-label">"Upload overlay"</div>
                <div class="settings-field-rows">
                    <FormRow label="Name">
                        <input
                            type="text"
                            class="settings-field-input"
                            placeholder="Barn floorplan"
                            prop:value=move || upload_name.get()
                            on:input=move |event| upload_name.set(event_target_value(&event))
                        />
                    </FormRow>
                    <FormRow label="Kind">
                        <select
                            class="settings-field-input"
                            prop:value=move || upload_kind.get()
                            on:change=move |event| upload_kind.set(event_target_value(&event))
                        >
                            <option value="image">"Image"</option>
                            <option value="svg">"SVG"</option>
                            <option value="geojson">"GeoJSON"</option>
                        </select>
                    </FormRow>
                    <FormRow label="Opacity">
                        <NumberField draft=upload_opacity class="settings-field-input" />
                    </FormRow>
                    <FormRow label="Storey">
                        <input
                            type="text"
                            class="settings-field-input"
                            placeholder="L1"
                            prop:value=move || upload_storey.get()
                            on:input=move |event| upload_storey.set(event_target_value(&event))
                        />
                    </FormRow>
                    <FormRow label="File">
                        <input
                            type="file"
                            class="settings-field-input overlay-file-input"
                            accept=".png,.jpg,.jpeg,.webp,.svg,.json,.geojson"
                            on:change=move |event| {
                                let input = event
                                    .target()
                                    .and_then(|target| target.dyn_into::<HtmlInputElement>().ok());
                                let file = input.and_then(|input| input.files()).and_then(|files| files.get(0));
                                upload_file.set(file);
                            }
                        />
                    </FormRow>
                </div>
                <label class="overlay-bounds-label">"Corners on the map (JSON list of [latitude, longitude])"
                    <textarea
                        class="settings-field-textarea overlay-bounds-editor"
                        placeholder="[[44.0,-93.0],[44.0,-92.9],[43.9,-92.9],[43.9,-93.0]]"
                        prop:value=move || upload_bounds.get()
                        on:input=move |event| upload_bounds.set(event_target_value(&event))
                    />
                </label>
                <div class="pipeline-save-row">
                    <button class="btn-primary" disabled=move || uploading.get() on:click=on_upload>
                        {move || if uploading.get() { "Uploading..." } else { "Upload overlay" }}
                    </button>
                    {move || error.get().map(|message| view! { <span class="daily-error" role="alert">{message}</span> })}
                    {move || notice.get().map(|message| view! { <span class="tone-badge ok">{message}</span> })}
                </div>
            </section>

            {move || (!is_loaded.get() && loading.get()).then(|| view! {
                <div class="empty-state"><p>"Loading overlays..."</p></div>
            })}
            {move || (is_loaded.get() && overlays.with(Vec::is_empty)).then(|| view! {
                <div class="empty-state"><p>"No overlays imported yet."</p></div>
            })}
            // Keyed: saving or switching one overlay leaves the texts of the others alone.
            <div class="overlay-list">
                <For each=move || overlays.get() key=|overlay| overlay.id.clone() let:overlay>
                    <OverlayCard overlay overlays />
                </For>
            </div>
        </div>
    }
}

#[component]
fn OverlayCard(overlay: MapOverlay, overlays: RwSignal<Vec<MapOverlay>>) -> impl IntoView {
    let overlay_id = overlay.id.clone();
    let id_of_card = overlay.id.clone();
    let current = Memo::new(move |_| overlays.with(|items| items.iter().find(|item| item.id == id_of_card).cloned()));
    let opacity = NumberDraft::of("Opacity", OPACITY, Signal::derive(move || {
        current.with(|overlay| overlay.as_ref().map(|overlay| overlay.opacity.to_string())).unwrap_or_default()
    }));
    let bounds_text: Draft<String> = Draft::of(Signal::derive(move || {
        current.with(|overlay| overlay.as_ref().map(|overlay| format_bounds(&overlay.bounds))).unwrap_or_default()
    }));
    // The box as clicked: a refused change has to put it back.
    let is_enabled = Draft::of(Signal::derive(move || {
        current.with(|overlay| overlay.as_ref().is_some_and(|overlay| overlay.enabled))
    }));
    let saving = RwSignal::new(false);
    let error: RwSignal<Option<String>> = RwSignal::new(None);

    let patch_enabled = {
        let overlay_id = overlay_id.clone();
        move |enabled: bool| {
            is_enabled.change(enabled);
            saving.set(true);
            error.set(None);
            let id = overlay_id.clone();
            spawn_local(async move {
                match patch_overlay(
                    &id,
                    MapOverlayUpdate {
                        enabled: Some(enabled),
                        ..MapOverlayUpdate::default()
                    },
                )
                .await
                {
                    Ok(updated) => overlays.update(|items| {
                        if let Some(existing) = items.iter_mut().find(|item| item.id == updated.id)
                        {
                            *existing = updated;
                        }
                    }),
                    Err(reason) => error.set(Some(not_saved(&[readable_refusal(&reason)]))),
                }
                is_enabled.saved(&enabled);
                saving.set(false);
            });
        }
    };

    let save_metadata = {
        let overlay_id = overlay_id.clone();
        move |_| {
            error.set(None);
            let sent_opacity = opacity.text().get_untracked();
            let sent_bounds = bounds_text.get_untracked();
            let opacity_value = match values_to_send([opacity]) {
                Ok([value]) => value,
                Err(problem) => return error.set(Some(problem)),
            };
            let bounds = match parse_bounds_json(&sent_bounds) {
                Ok(bounds) => bounds,
                Err(problem) => return error.set(Some(not_saved(&[problem]))),
            };
            saving.set(true);
            let id = overlay_id.clone();
            spawn_local(async move {
                match patch_overlay(
                    &id,
                    MapOverlayUpdate {
                        opacity: opacity_value,
                        bounds: Some(bounds),
                        ..MapOverlayUpdate::default()
                    },
                )
                .await
                {
                    Ok(updated) => {
                        overlays.update(|items| {
                            if let Some(existing) = items.iter_mut().find(|item| item.id == updated.id) {
                                *existing = updated;
                            }
                        });
                        opacity.text().saved(&sent_opacity);
                        bounds_text.saved(&sent_bounds);
                    }
                    Err(reason) => error.set(Some(not_saved(&[readable_refusal(&reason)]))),
                }
                saving.set(false);
            });
        }
    };

    let remove_overlay = {
        let overlay_id = overlay_id.clone();
        move |_| {
            saving.set(true);
            error.set(None);
            let id = overlay_id.clone();
            spawn_local(async move {
                match delete_overlay(&id).await {
                    Ok(()) => overlays.update(|items| items.retain(|item| item.id != id)),
                    Err(reason) => error.set(Some(format!("Not deleted. {}", readable_refusal(&reason)))),
                }
                saving.set(false);
            });
        }
    };

    view! {
        <section class="diag-card overlay-card">
            <div class="overlay-card-header">
                <div>
                    <div class="pipeline-section-label">{overlay.name.clone()}</div>
                    <div class="overlay-meta-row">
                        <span class="tone-badge neutral">{overlay.kind.clone()}</span>
                        <span class="muted">{overlay.mime.clone()}</span>
                        {overlay.storey.clone().map(|storey| view! {
                            <span class="tone-badge info">{storey}</span>
                        })}
                    </div>
                </div>
                <div class="overlay-card-actions">
                    <a class="btn-sm" href=overlay.content_url.clone() target="_blank">"Open"</a>
                    <button class="btn-sm btn-sm--danger" disabled=move || saving.get() on:click=remove_overlay>
                        "Delete"
                    </button>
                </div>
            </div>

            <div class="settings-field-rows">
                <label class="rule-enabled-toggle overlay-enabled-toggle">
                    <input
                        type="checkbox"
                        class="settings-field-input"
                        prop:checked=move || is_enabled.get()
                        on:change=move |event| patch_enabled(event_target_checked(&event))
                    />
                    <span>"Enabled"</span>
                </label>
                <FormRow label="Opacity">
                    <NumberField draft=opacity class="settings-field-input" />
                </FormRow>
                <label class="overlay-bounds-label">"Corners on the map (JSON list of [latitude, longitude])"
                    <textarea
                        class="settings-field-textarea overlay-bounds-editor overlay-bounds-editor--compact"
                        prop:value=move || bounds_text.get()
                        on:input=move |event| bounds_text.change(event_target_value(&event))
                    />
                </label>
            </div>
            <div class="pipeline-save-row">
                <button class="btn-sm" disabled=move || saving.get() on:click=save_metadata>
                    "Save geometry"
                </button>
                {move || error.get().map(|message| view! { <span class="daily-error" role="alert">{message}</span> })}
            </div>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bounds_accepts_empty_or_four_corners() {
        assert!(parse_bounds_json("").unwrap().is_empty());
        assert_eq!(
            parse_bounds_json("[[44,-93],[44,-92.9],[43.9,-92.9],[43.9,-93]]")
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn parse_bounds_rejects_bad_shapes() {
        assert!(parse_bounds_json("[[44,-93]]").is_err());
        assert!(parse_bounds_json("[[144,-93],[44,-92.9],[43.9,-92.9],[43.9,-93]]").is_err());
    }
}
