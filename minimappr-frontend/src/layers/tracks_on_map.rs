//! Which tracks the map really marks, and which calls that leaves to them.
//!
//! The invariant of the map while the raw call layer is on: **every located call is
//! represented by itself, by the drawn marker of its track, or by a drawn bird that
//! has a position.** So nothing is hidden because of what a track or bird could show;
//! only because of what is drawn.

use crate::layers::birds_on_map::{birds_on_map, is_on_earth, BirdsOnMap};
use crate::state::{AppState, Detection, Track};
use leptos::prelude::*;
use std::collections::HashSet;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TracksOnMap {
    marked_track_ids: HashSet<String>,
    /// Would be marked, but a drawn bird is there in their place.
    track_ids_left_to_birds: HashSet<String>,
}

impl TracksOnMap {
    pub(super) fn new(track_layer_is_shown: bool, tracks: &[Track], birds: &BirdsOnMap) -> Self {
        if !track_layer_is_shown {
            return Self::default();
        }
        let (left_to_birds, marked): (Vec<_>, Vec<_>) = tracks
            .iter()
            .filter(|track| track.position_geo.as_ref().is_some_and(is_on_earth))
            .partition(|track| birds.stand_in_for_track(&track.track_id, track.location_evidence()));
        let ids = |tracks: Vec<&Track>| tracks.into_iter().map(|track| track.track_id.clone()).collect();
        Self { marked_track_ids: ids(marked), track_ids_left_to_birds: ids(left_to_birds) }
    }

    pub fn marked_track_ids(&self) -> &HashSet<String> {
        &self.marked_track_ids
    }

    /// A bird in the place of a track also takes over the track's calls, but only
    /// those of which it shows as much.
    pub fn stand_in_for_call(&self, call: &Detection, birds: &BirdsOnMap) -> bool {
        call.track_id.as_ref().is_some_and(|track_id| {
            self.marked_track_ids.contains(track_id)
                || (self.track_ids_left_to_birds.contains(track_id) && birds.show_the_track_of_call(call))
        })
    }
}

/// A memo, so that a poll that moves no track on or off the map redraws no call.
pub fn tracks_on_map(state: &AppState) -> Memo<TracksOnMap> {
    let (tracks, map_layers) = (state.tracks, state.map_layers);
    let birds = birds_on_map(state);
    Memo::new(move |_| {
        let is_shown = map_layers.with(|layers| layers.tracks);
        birds.with(|birds| tracks.with(|tracks| TracksOnMap::new(is_shown, tracks, birds)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::bird_entities::map_drawing;
    use crate::layers::birds_on_map::test_birds::robin;
    use crate::layers::detections::calls_to_draw;
    use crate::state::BirdEntity;
    use serde_json::{json, Value};

    fn track(tier: Option<&str>, has_position: bool) -> Track {
        let position = has_position.then(|| json!({ "lat": 40.0, "lon": -88.0, "alt_m": null }));
        serde_json::from_value(json!({ "id": "track-robin", "capability_tier": tier, "position_geo": position })).unwrap()
    }

    fn located_call(id: &str, track_id: Option<&str>) -> Detection {
        serde_json::from_value(json!({
            "id": id, "label": "American Robin", "spatial_display_mode": "localized", "track_id": track_id,
            "position_geo": { "lat": 40.0, "lon": -88.0, "alt_m": null },
        }))
        .unwrap()
    }

    /// Birds in every state, linked to `call-0` or to nothing, on the track or on none.
    fn possible_birds() -> Vec<BirdEntity> {
        let mut birds = vec![];
        for state in ["pinpointed", "direction_known", "heard_nearby", "a_new_state"] {
            for linked_call_id in [Some("call-0"), None] {
                for track_id in [Some("track-robin"), None] {
                    for has_geometry in [true, false] {
                        let mut bird = robin(state);
                        bird.canonical_detection_id = linked_call_id.map(str::to_string);
                        bird.track_id = track_id.map(str::to_string);
                        if !has_geometry {
                            (bird.position_geo, bird.bearing) = (None, None);
                        }
                        birds.push(bird);
                    }
                }
            }
        }
        birds
    }

    fn possible_track_lists() -> Vec<Vec<Track>> {
        let tiers = [Some("full_3d"), Some("classification_only"), Some("a_new_tier"), None];
        let mut lists: Vec<Vec<Track>> =
            tiers.iter().flat_map(|tier| [vec![track(*tier, true)], vec![track(*tier, false)]]).collect();
        lists.push(vec![]);
        lists
    }

    fn ids(features: &[Value]) -> Vec<&str> {
        features.iter().map(|feature| feature["properties"]["id"].as_str().unwrap()).collect()
    }

    #[test]
    fn every_located_call_is_represented_by_itself_its_drawn_track_or_its_drawn_bird() {
        let calls = [None, Some("track-robin"), Some("track-not-in-the-list")]
            .iter()
            .enumerate()
            .flat_map(|(index, track_id)| {
                [located_call("call-0", *track_id), located_call(&format!("call-other-{index}"), *track_id)]
            })
            .collect::<Vec<_>>();
        let birds = possible_birds();
        let mut scene_count = 0;
        for (index, first_bird) in birds.iter().enumerate() {
            for second_bird in &birds[index..] {
                let mut second_bird = second_bird.clone();
                second_bird.id = "bird-second".into();
                let scene_birds = [first_bird.clone(), second_bird];
                for bird_layer_is_shown in [true, false] {
                    let birds_on_map = BirdsOnMap::new(bird_layer_is_shown, &scene_birds);
                    let shown_birds = if bird_layer_is_shown { &scene_birds[..] } else { &[] };
                    // What is handed to the map, not what the rules believe.
                    let drawing = map_drawing(shown_birds, |_| false, |_| false);
                    let bird_positions = ids(drawing["points"].as_array().unwrap());
                    for tracks in possible_track_lists() {
                        for track_layer_is_shown in [true, false] {
                            let tracks_on_map = TracksOnMap::new(track_layer_is_shown, &tracks, &birds_on_map);
                            for call in &calls {
                                scene_count += 1;
                                let is_drawn =
                                    !calls_to_draw([call.clone()], &birds_on_map, &tracks_on_map, &[]).is_empty();
                                let has_marked_track = call
                                    .track_id
                                    .as_ref()
                                    .is_some_and(|id| tracks_on_map.marked_track_ids().contains(id));
                                let has_drawn_bird = scene_birds.iter().any(|bird| {
                                    let is_linked = bird.canonical_detection_id.as_ref() == Some(&call.event_id);
                                    // Without the track layer nothing links the bird to the track's other calls.
                                    let is_on_its_track = track_layer_is_shown
                                        && bird.track_id.is_some()
                                        && bird.track_id == call.track_id;
                                    (is_linked || is_on_its_track) && bird_positions.contains(&bird.id.as_str())
                                });
                                assert!(
                                    is_drawn || has_marked_track || has_drawn_bird,
                                    "{} is nowhere: birds {scene_birds:?} (layer {bird_layer_is_shown}), \
                                     tracks {tracks:?} (layer {track_layer_is_shown})",
                                    call.event_id,
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(scene_count > 10_000);
    }

    #[test]
    fn a_track_and_its_calls_are_not_both_drawn() {
        let calls = [located_call("call-7", Some("track-robin"))];
        for birds in [BirdsOnMap::default(), BirdsOnMap::new(true, &[robin("pinpointed")])] {
            let tracks = TracksOnMap::new(true, &[track(Some("full_3d"), true)], &birds);
            assert!(calls_to_draw(calls.clone(), &birds, &tracks, &[]).is_empty());
        }
    }
}
