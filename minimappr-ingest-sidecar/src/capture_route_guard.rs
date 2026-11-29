//! Loopback-only guard for the `/api/v1/capture/*` render/encode routes.
//!
//! The sidecar listens on all interfaces (firmware nodes POST ingest to it),
//! but the capture routes read and write caller-named filesystem paths (file
//! IPC with the co-located Python process). From the LAN they would be an
//! unauthenticated arbitrary file read/write/OOM primitive, so they serve
//! loopback peers only. A request without a peer address (router not served
//! with connect info) is refused, not trusted.

use std::net::SocketAddr;

use axum::extract::{ConnectInfo, Request};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;

pub(crate) fn peer_is_loopback(peer: Option<SocketAddr>) -> bool {
    matches!(peer, Some(address) if address.ip().is_loopback())
}

pub(crate) async fn loopback_peers_only(request: Request, next: Next) -> Response {
    let peer = request.extensions().get::<ConnectInfo<SocketAddr>>().map(|ConnectInfo(address)| *address);
    if !peer_is_loopback(peer) {
        let detail = "capture routes read and write server paths and are served to loopback clients only";
        return (StatusCode::FORBIDDEN, Json(serde_json::json!({ "detail": detail }))).into_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::routing::post;
    use axum::Router;
    use tower::ServiceExt;

    fn guarded_router() -> Router {
        Router::new()
            .route("/api/v1/capture/render/mvdr-file", post(|| async { "ok" }))
            .route_layer(axum::middleware::from_fn(loopback_peers_only))
    }

    async fn status_from(peer: Option<&str>) -> StatusCode {
        let mut request = axum::http::Request::post("/api/v1/capture/render/mvdr-file").body(Body::empty()).unwrap();
        if let Some(peer) = peer {
            request.extensions_mut().insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
        }
        guarded_router().oneshot(request).await.unwrap().status()
    }

    #[tokio::test]
    async fn only_loopback_peers_reach_capture_routes() {
        assert_eq!(status_from(Some("127.0.0.1:4000")).await, StatusCode::OK);
        assert_eq!(status_from(Some("[::1]:4000")).await, StatusCode::OK);
        assert_eq!(status_from(Some("192.168.1.20:4000")).await, StatusCode::FORBIDDEN);
        assert_eq!(status_from(None).await, StatusCode::FORBIDDEN);
    }
}
