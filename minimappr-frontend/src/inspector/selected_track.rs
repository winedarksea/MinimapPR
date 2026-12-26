//! A selected track.

use super::page_links::TrendsLink;
use super::parts::{or_not_recorded, words_of, ActionRow, NameAndFacts, TechnicalDetails};
use super::place::{place_of_track, PlaceBlock};
use super::selected_call::covariance_text;
use crate::audio::track_actions::TrackAudioActions;
use crate::event_text::{age_text, percent_text};
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::CenterOnMapButton;
use crate::panels::tracks::track_score_text;
use crate::state::{LocationEvidence, Track};
use crate::ui::{short_id, track_status_chip_class};
use crate::voice_labels::is_voice;
use leptos::prelude::*;

const SHORT_TRACK_ID_LENGTH: usize = 8;

fn technical_rows(track: &Track) -> Vec<(&'static str, String)> {
    let source = match track.track_kind.as_deref() {
        Some("ble") => "Bluetooth",
        _ => "Acoustic",
    };
    let mut rows = vec![
        ("Track ID", track.track_id.clone()),
        ("Source", source.to_string()),
        ("Track quality", or_not_recorded(track.tqi.map(percent_text))),
        ("Contributors", track.contributor_count.to_string()),
        ("Category", or_not_recorded(track.label_category.clone())),
        ("Capability", or_not_recorded(track.capability_tier.clone())),
    ];
    if track.location_evidence() == LocationEvidence::Located {
        rows.push(("Covariance", covariance_text(track.position_covariance_m2.as_ref())));
    }
    rows
}

#[component]
pub fn SelectedTrack(track: Memo<Track>) -> impl IntoView {
    let now_ms = ticking_now_ms();
    let track_id = track.with_untracked(|track| track.track_id.clone());
    let name = move || {
        track.with(|track| {
            track
                .label
                .clone()
                .unwrap_or_else(|| format!("Track {}", short_id(&track.track_id, SHORT_TRACK_ID_LENGTH)))
        })
    };
    let status = move || track.with(|track| track.status.clone());
    let map_anchor = Memo::new(move |_| {
        track.with(|track| track.position_geo.as_ref().map(|geo| (geo.lat, geo.lon)))
    });

    view! {
        <NameAndFacts name=Signal::derive(name)>
            <span>{move || format!("Last heard {}", age_text(track.with(|track| track.last_update_ns), now_ms.get()))}</span>
            // "Track", so that "confirmed" is not read as a person's review.
            <span class=move || track_status_chip_class(status().as_deref())>
                {move || format!("Track {}", status().map_or("status unknown".to_string(), |status| words_of(&status).to_lowercase()))}
            </span>
            <span>{move || track.with(track_score_text)}</span>
        </NameAndFacts>
        <PlaceBlock place=Signal::derive(move || track.with(place_of_track)) />
        <ActionRow>
            <TrackAudioActions track_id />
            <TrendsLink
                label=Signal::derive(move || track.with(|track| track.label.clone()))
                is_voice=Signal::derive(move || {
                    track.with(|track| is_voice(track.label.as_deref(), track.label_category.as_deref()))
                })
            />
            <CenterOnMapButton map_anchor title="Center the map on the track's marker" />
        </ActionRow>
        <TechnicalDetails rows=Signal::derive(move || track.with(technical_rows)) />
    }
}
