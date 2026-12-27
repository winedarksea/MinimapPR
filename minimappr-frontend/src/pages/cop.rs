use crate::api::{get_linked_call, LinkedCallAnswer};
use crate::layers::cop_highlight::detection_map_anchor;
use crate::map::bindings::pan_to;
use crate::state::selection::{CallFromAddress, CallLookup};
use crate::state::{AppState, CopItemKind, CopRecord, CopSelection, SelectedCopItem};
use crate::url_encoding::{decode_query_component, encode_uri_component_pure};
use crate::workspace::live_map_panels::{use_shown_live_map_panel, LiveMapPanel};
use crate::workspace::MapWorkspace;
use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos_router::hooks::use_location;

const LIVE_MAP_PATH: &str = "/cop";
const CALL_PARAMETER: &str = "call";

/// The live map with this call selected, also in another tab.
pub fn call_on_live_map_address(call_id: &str) -> String {
    format!("{LIVE_MAP_PATH}?{CALL_PARAMETER}={}", encode_uri_component_pure(call_id))
}

/// From the raw `use_location().search`; a decoded one would break an id with a "%".
fn call_in_query(query: &str) -> Option<String> {
    query
        .trim_start_matches('?')
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(name, _)| *name == CALL_PARAMETER)
        .and_then(|(_, value)| decode_query_component(value))
        .filter(|call_id| !call_id.is_empty())
}

#[component]
pub fn CopPage() -> impl IntoView {
    select_call_of_the_address();
    load_call_of_the_address();
    let workspace = view! { <MapWorkspace /> };
    // After the workspace: its own first centering must run before this one.
    center_on_call_of_the_address();
    workspace
}

fn select_call_of_the_address() {
    let state = use_context::<AppState>().expect("AppState");
    let shown_panel = use_shown_live_map_panel();
    let query = use_location().search;
    let call_id = Memo::new(move |_| query.with(|query| call_in_query(query)));
    Effect::new(move |_| {
        let call_id = call_id.get();
        state.call_from_address.set(call_id.clone().map(CallFromAddress::new));
        if let Some(call_id) = call_id {
            state.select_cop_item(CopItemKind::Detection, call_id);
            shown_panel.show(LiveMapPanel::Map);
        }
    });
}

/// From the server and not from the page that led here: it may be gone since.
fn load_call_of_the_address() {
    let state = use_context::<AppState>().expect("AppState");
    let (call_from_address, review_drafts) = (state.call_from_address, state.review_drafts);
    let request = Memo::new(move |_| call_from_address.with(|call| call.as_ref().map(CallFromAddress::request)));
    Effect::new(move |_| {
        let Some(this_request) = request.get() else { return };
        spawn_local(async move {
            let answer = get_linked_call(&this_request.0).await;
            // The review store is keyed by call, so it takes the answer whatever is shown now.
            if let Ok(LinkedCallAnswer::Stored { saved_review, .. }) = &answer {
                review_drafts.update(|drafts| drafts.load_succeeded(&this_request.0, (**saved_review).clone()));
            }
            // The page was left, or shows another call.
            if request.try_get_untracked().flatten().as_ref() != Some(&this_request) {
                return;
            }
            let lookup = match answer {
                Ok(LinkedCallAnswer::Stored { call, .. }) => CallLookup::Found(call),
                Ok(LinkedCallAnswer::Gone) => CallLookup::Gone,
                Err(reason) => CallLookup::Failed { reason },
            };
            call_from_address.update(|call| {
                if let Some(call) = call {
                    call.lookup = lookup;
                }
            });
        });
    });
}

fn center_on_call_of_the_address() {
    let state = use_context::<AppState>().expect("AppState");
    let centered_on = StoredValue::new(None::<String>);
    Effect::new(move |_| {
        let Some(id) = state.call_from_address.with(|call| call.as_ref().map(|call| call.id.clone())) else { return };
        if centered_on.with_value(|centered_on| centered_on.as_ref() == Some(&id)) {
            return;
        }
        // Not if somebody chose another item while it loaded.
        let named_call = CopSelection::new(CopItemKind::Detection, id.clone());
        let Some(SelectedCopItem { record: Some(CopRecord::Detection(call)), .. }) =
            state.selected_item.get().filter(|item| item.selection == named_call)
        else {
            return;
        };
        let Some((lat, lon)) = state.nodes.with(|nodes| detection_map_anchor(&call, nodes)) else { return };
        pan_to(lat, lon);
        // The map centers itself once, when the first list arrives; then this must win again.
        let has_a_list = state.nodes.with(|nodes| !nodes.is_empty())
            || state.tracks.with(|tracks| !tracks.is_empty())
            || state.detections.with(|calls| !calls.is_empty());
        if has_a_list {
            centered_on.set_value(Some(id));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_survives_the_address() {
        for id in ["call-0", "p%41q", "barn/north #2 & 100%", "é+?"] {
            let address = call_on_live_map_address(id);
            assert_eq!(call_in_query(address.strip_prefix(LIVE_MAP_PATH).unwrap()).as_deref(), Some(id));
        }
        assert_eq!(call_in_query("?call=&zone=1"), None);
        assert_eq!(call_in_query(""), None);
    }
}
