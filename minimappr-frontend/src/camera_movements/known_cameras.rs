//! The cameras this browser knows by name, for their Stop while the list of devices is missing.

use super::board::CameraLine;
use crate::prefs;
use crate::state::feed_health::FeedAvailability;
use crate::state::{AppState, PolledFeed};
use leptos::prelude::*;
use std::collections::BTreeMap;

const STORAGE_KEY: &str = "mmp.known_cameras.v1";
const STATE_NOT_KNOWN: &str = "State not known.";

/// Names by id. Kept in the browser: a page can be opened while the server has no list.
#[derive(Clone, Copy)]
pub(super) struct KnownCameras(RwSignal<BTreeMap<String, String>>);

impl KnownCameras {
    pub fn load() -> Self {
        Self(RwSignal::new(prefs::get_json(STORAGE_KEY).unwrap_or_default()))
    }

    fn replace(self, cameras: BTreeMap<String, String>) {
        if self.0.with_untracked(|known| *known != cameras) {
            prefs::set_json(STORAGE_KEY, &cameras);
            self.0.set(cameras);
        }
    }

    pub fn remember(self, camera_id: &str, camera_name: &str) {
        let mut cameras = self.0.get_untracked();
        cameras.insert(camera_id.to_string(), camera_name.to_string());
        self.replace(cameras);
    }

    /// A list that arrived is complete: a camera that is not in it was removed.
    pub fn follow_the_list_of_devices(self) {
        let state = use_context::<AppState>().expect("AppState");
        let nodes_feed = state.feed_health.availability(PolledFeed::Nodes);
        let listed = Memo::new(move |_| {
            nodes_feed.with(|feed| *feed == FeedAvailability::Current).then(|| {
                state.ptz_nodes.with(|nodes| nodes.iter().map(|node| node.node_id.clone()).collect::<Vec<_>>())
            })
        });
        Effect::new(move |_| {
            let Some(camera_ids) = listed.get() else { return };
            let known = self.0.get_untracked();
            let name_of = |id: String| (id.clone(), known.get(&id).cloned().unwrap_or(id));
            self.replace(camera_ids.into_iter().map(name_of).collect());
        });
    }

    /// Reactive.
    pub fn names(self) -> BTreeMap<String, String> {
        self.0.get()
    }
}

/// Why the list never came. None while it still loads, or once it was there.
pub(super) fn missing_list_reason() -> Memo<Option<String>> {
    let state = use_context::<AppState>().expect("AppState");
    let nodes_feed = state.feed_health.availability(PolledFeed::Nodes);
    Memo::new(move |_| {
        nodes_feed.with(|feed| match feed {
            FeedAvailability::Failed { reason } => Some(reason.clone()),
            _ => None,
        })
    })
}

/// Adds a line for each known camera without one. It names no movement, because none is known.
pub(super) fn with_known_cameras(lines: Vec<CameraLine>, known: BTreeMap<String, String>) -> Vec<CameraLine> {
    let mut by_id: BTreeMap<String, CameraLine> = known
        .into_iter()
        .map(|(camera_id, camera_name)| {
            let movement_texts = vec![STATE_NOT_KNOWN.to_string()];
            (camera_id.clone(), CameraLine { camera_id, camera_name, movement_texts, ..Default::default() })
        })
        .collect();
    for mut line in lines {
        // A refusal does not say whether the camera moves for somebody else.
        if line.has_only_a_refusal() {
            line.movement_texts.push(STATE_NOT_KNOWN.to_string());
        }
        by_id.insert(line.camera_id.clone(), line);
    }
    by_id.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_camera_that_moves_keeps_its_own_line_and_the_order_stays() {
        let moving = CameraLine {
            camera_id: "b".into(), camera_name: "Barn".into(), movement_texts: vec!["Running: x".into()], ..Default::default()
        };
        let known = ["a", "b", "c"].map(|id| (id.to_string(), id.to_uppercase())).into();
        let lines = with_known_cameras(vec![moving.clone()], known);
        assert_eq!(lines.iter().map(|line| line.camera_name.as_str()).collect::<Vec<_>>(), ["A", "Barn", "C"]);
        assert_eq!(lines[1], moving);
        assert_eq!(lines[0].movement_texts, [STATE_NOT_KNOWN]);
    }
}
