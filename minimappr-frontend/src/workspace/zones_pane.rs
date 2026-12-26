//! Zones drawer of the COP workspace: the zone list with occupancy.

use crate::map::bindings::pan_to;
use crate::state::{AppState, CopItemKind, CopSelection, ZoneSpec};
use crate::ui::cop_sidebar_element_id;
use leptos::prelude::*;

#[component]
pub fn ZonesPane() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let zones = state.zones;
    let occupancy = state.zone_occupancy;
    let selected_cop_item = state.selected_cop_item;
    // Compared, so that a poll without news keeps the rows, and with them the focus.
    let zones_with_occupancy = Memo::new(move |_| {
        occupancy.with(|states| {
            let is_occupied = |zone: &ZoneSpec| states.iter().any(|state| state.zone_id == zone.id && state.occupied);
            zones.with(|zones| zones.iter().map(|zone| (zone.clone(), is_occupied(zone))).collect::<Vec<_>>())
        })
    });

    view! {
        <div class="tab-pane">
            {move || {
                let zone_list = zones_with_occupancy.get();
                if zone_list.is_empty() {
                    return view! { <div class="empty-state">"No zones configured"</div> }.into_any();
                }

                view! {
                    <ul class="compact-list">
                        {zone_list.into_iter().map(|(zone, occupied)| {
                            let zone_id = zone.id.clone();
                            let click_id = zone_id.clone();
                            let element_id = cop_sidebar_element_id(CopItemKind::Zone, &zone_id);
                            let row_class = move || {
                                let selected = selected_cop_item.get();
                                let is_selected = selected
                                    .as_ref()
                                    .is_some_and(|item| item.kind == CopItemKind::Zone && item.id == zone_id);
                                match (occupied, is_selected) {
                                    (true, true) => "compact-row cop-row-selected zone-row-occupied",
                                    (true, false) => "compact-row zone-row-occupied",
                                    (false, true) => "compact-row cop-row-selected",
                                    (false, false) => "compact-row",
                                }
                            };
                            let center = zone_center(&zone);
                            view! {
                                <li>
                                    <button
                                        type="button"
                                        id=element_id
                                        class=row_class
                                        on:click=move |_| {
                                            selected_cop_item.set(Some(CopSelection::new(
                                                CopItemKind::Zone,
                                                click_id.clone(),
                                            )));
                                            if let Some((lat, lon)) = center {
                                                pan_to(lat, lon);
                                            }
                                        }
                                    >
                                        <span class="row-status-dot age-fresh"></span>
                                        <span class="row-label">{zone.name}</span>
                                        <span class="row-summary-meta">
                                            <span class="conf-pill">{zone.zone_type}</span>
                                            <span class="conf-pill">{if occupied { "occupied" } else { "clear" }}</span>
                                        </span>
                                    </button>
                                </li>
                            }
                        }).collect_view()}
                    </ul>
                }.into_any()
            }}
        </div>
    }
}

fn zone_center(zone: &ZoneSpec) -> Option<(f64, f64)> {
    let mut lat_sum = 0.0;
    let mut lon_sum = 0.0;
    let mut count = 0.0;
    for point in &zone.polygon_geo {
        if point.len() >= 2 {
            lat_sum += point[0];
            lon_sum += point[1];
            count += 1.0;
        }
    }
    (count > 0.0).then_some((lat_sum / count, lon_sum / count))
}
