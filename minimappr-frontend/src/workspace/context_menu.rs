use super::menu_place::lift_above_strips;
use super::zones::draft::{StarterSquare, ZoneDraft};
use super::zones::row::begin_zone_draft_on_map;
use super::zones::starter_square::DEFAULT_HALF_WIDTH_M;
use super::zones_pane::next_zone_id;
use crate::api::aim_ptz_node_at_ground;
use crate::camera_movements::use_camera_movements;
use crate::map::bindings::pan_to;
use crate::state::{AppState, NodeStatus, SiteOriginSnapshot};
use leptos::prelude::*;
use wasm_bindgen_futures::{spawn_local, JsFuture};

const EARTH_RADIUS_M: f64 = 6_371_000.0;

/// Latitude and longitude.
type MapPoint = (f64, f64);

fn point_text((lat, lon): MapPoint) -> String {
    format!("{lat:.6}, {lon:.6}")
}

#[component]
pub fn MapContextMenu() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let menu = state.map_context_menu;
    let ptz_nodes = state.ptz_nodes;
    let config = state.config;
    let cameras = use_camera_movements();
    let menu_element = NodeRef::new();
    let lift_px = lift_above_strips(menu_element);
    // Of the point it was asked for: an answer takes seconds, and the menu may be open elsewhere by then.
    let action_status = RwSignal::new(None::<(MapPoint, String)>);
    let is_open_at = move |point: MapPoint| {
        menu.with_untracked(|open| open.as_ref().is_some_and(|open| (open.lat, open.lon) == point))
    };
    // False: nobody sees it, because the menu, or the whole page, is not there any more.
    let say_at = move |point: MapPoint, text: String| {
        is_open_at(point) && action_status.try_set(Some((point, text))).is_none()
    };

    let close_menu = move |_| {
        action_status.set(None);
        menu.set(None);
    };

    view! {
        {move || {
            let Some(menu_state) = menu.get() else {
                return ().into_any();
            };
            let point = (menu_state.lat, menu_state.lon);
            let target_m = config
                .get()
                .and_then(|snapshot| snapshot.site_origin)
                .map(|origin| geo_to_local_m(&origin, menu_state.lat, menu_state.lon));
            let positioned_ptz_nodes = nearby_ptz_nodes(&ptz_nodes.get(), menu_state.lat, menu_state.lon);
            let zone_state = state.clone();
            let position_style = format!(
                "left: {:.0}px; top: {:.0}px;",
                menu_state.screen_x.clamp(12.0, 9_999.0),
                menu_state.screen_y.clamp(12.0, 9_999.0),
            );
            view! {
                <div
                    class="map-context-menu"
                    node_ref=menu_element
                    style=move || format!("{position_style} margin-top: -{:.0}px;", lift_px.get())
                    role="menu"
                >
                    <div class="map-context-menu-head">
                        <span class="tone-badge neutral">"Map point"</span>
                        <button class="map-context-close" type="button" on:click=close_menu aria-label="Close context menu">
                            <span class="material-symbols-rounded" aria-hidden="true">"close"</span>
                        </button>
                    </div>
                    <code>{point_text(point)}</code>
                    <div class="map-context-actions">
                        <button
                            type="button"
                            on:click=move |_| {
                                let text = point_text(point);
                                say_at(point, "Copying coordinates...".to_string());
                                spawn_local(async move {
                                    match copy_text_to_clipboard(text).await {
                                        Ok(()) => say_at(point, "Coordinates copied".to_string()),
                                        Err(reason) => say_at(point, reason),
                                    };
                                });
                            }
                        >
                            "Copy coords"
                        </button>
                        <button
                            type="button"
                            on:click=move |_| {
                                pan_to(menu_state.lat, menu_state.lon);
                                menu.set(None);
                            }
                        >
                            "Center map here"
                        </button>
                        <button
                            type="button"
                            title="Create a starter square zone centered on this point"
                            on:click=move |_| {
                                let mut draft = ZoneDraft::new_zone(next_zone_id());
                                draft.place_square(StarterSquare {
                                    center: [menu_state.lat, menu_state.lon],
                                    half_width_m: DEFAULT_HALF_WIDTH_M,
                                });
                                begin_zone_draft_on_map(&zone_state, draft);
                                action_status.set(None);
                                menu.set(None);
                            }
                        >
                            "Draw zone from here"
                        </button>
                    </div>

                    <div class="map-context-section">
                        <span class="map-context-label">
                            {match positioned_ptz_nodes.len() {
                                0 | 1 => "Aim a camera here".to_string(),
                                count => format!("Aim a camera here: {count}, nearest first"),
                            }}
                        </span>
                        {if positioned_ptz_nodes.is_empty() {
                            view! { <div class="map-context-empty">"No camera has a place on the map"</div> }.into_any()
                        } else {
                            view! {
                                <div class="map-context-effector-list">
                                    {positioned_ptz_nodes.into_iter().map(|node| {
                                        let node_id = node.node_id.clone();
                                        let armed = node.ptz_status.as_ref().map(|status| status.armed).unwrap_or(false);
                                        let disabled_reason = if target_m.is_none() {
                                            Some("The site needs an origin before a camera can be aimed at a place")
                                        } else {
                                            None
                                        };
                                        let button_label = node.node_id.clone();
                                        view! {
                                            <button
                                                type="button"
                                                disabled=disabled_reason.is_some()
                                                title=disabled_reason.unwrap_or("Aim this camera at the map point")
                                                on:click=move |_| {
                                                    let Some(target_m) = target_m else {
                                                        say_at(point, "The site needs an origin before a camera can be aimed at a place".to_string());
                                                        return;
                                                    };
                                                    let node_id = node_id.clone();
                                                    let text = format!("Aim at map point {}", point_text(point));
                                                    say_at(point, format!("Aiming {node_id}..."));
                                                    spawn_local(async move {
                                                        let request = aim_ptz_node_at_ground(&node_id, target_m);
                                                        let tell = move |reason| say_at(point, reason);
                                                        let has_arrived =
                                                            cameras.request_move(&node_id, &text, request, tell).await;
                                                        if has_arrived && is_open_at(point) {
                                                            menu.set(None);
                                                        }
                                                    });
                                                }
                                            >
                                                <span>{button_label}</span>
                                                <small>{if armed { "armed" } else { "disarmed" }}</small>
                                            </button>
                                        }
                                    }).collect_view()}
                                </div>
                            }.into_any()
                        }}
                    </div>
                    {move || action_status.get().filter(|(said_at, _)| *said_at == point).map(|(_, status)| view! {
                        <span class="map-context-status">{status}</span>
                    })}
                </div>
            }.into_any()
        }}
    }
}

// `nodes` is expected to already be filtered to `ptz_camera`-capable nodes
// (see AppState::ptz_nodes); this only narrows to those with a geo position and
// sorts by distance to the clicked point.
fn nearby_ptz_nodes(nodes: &[NodeStatus], lat: f64, lon: f64) -> Vec<NodeStatus> {
    let mut positioned = nodes
        .iter()
        .filter(|node| node.position_geo.is_some())
        .cloned()
        .collect::<Vec<_>>();
    positioned.sort_by(|left, right| {
        let left_distance = left
            .position_geo
            .as_ref()
            .map(|geo| distance_m_between_points(lat, lon, geo.lat, geo.lon))
            .unwrap_or(f64::INFINITY);
        let right_distance = right
            .position_geo
            .as_ref()
            .map(|geo| distance_m_between_points(lat, lon, geo.lat, geo.lon))
            .unwrap_or(f64::INFINITY);
        left_distance.total_cmp(&right_distance)
    });
    positioned
}

fn geo_to_local_m(origin: &SiteOriginSnapshot, lat: f64, lon: f64) -> [f64; 2] {
    let origin_lat_rad = origin.lat.to_radians();
    let north_m = (lat - origin.lat).to_radians() * EARTH_RADIUS_M;
    let east_m = (lon - origin.lon).to_radians() * EARTH_RADIUS_M * origin_lat_rad.cos();
    [east_m, north_m]
}

fn distance_m_between_points(
    source_lat: f64,
    source_lon: f64,
    target_lat: f64,
    target_lon: f64,
) -> f64 {
    let delta_lat = (target_lat - source_lat).to_radians();
    let delta_lon = (target_lon - source_lon).to_radians();
    let source_lat = source_lat.to_radians();
    let target_lat = target_lat.to_radians();
    let a = (delta_lat / 2.0).sin().powi(2)
        + source_lat.cos() * target_lat.cos() * (delta_lon / 2.0).sin().powi(2);
    2.0 * EARTH_RADIUS_M * a.sqrt().atan2((1.0 - a).sqrt())
}

async fn copy_text_to_clipboard(text: String) -> Result<(), String> {
    let window = web_sys::window().ok_or_else(|| "Clipboard unavailable".to_string())?;
    let clipboard = window.navigator().clipboard();
    JsFuture::from(clipboard.write_text(&text))
        .await
        .map(|_| ())
        .map_err(|_| "Clipboard write failed".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geo_to_local_m_uses_east_north_axes() {
        let origin = SiteOriginSnapshot {
            lat: 45.0,
            lon: -93.0,
            alt_m: Some(260.0),
            reconcile_delay_seconds: None,
            mode: None,
            source: None,
        };

        let local = geo_to_local_m(&origin, 45.001, -92.999);

        assert!(local[0] > 78.0 && local[0] < 79.5);
        assert!(local[1] > 111.0 && local[1] < 112.0);
    }
}
