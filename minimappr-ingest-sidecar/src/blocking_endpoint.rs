//! Runs a synchronous endpoint body (STFT, WAV / file I/O) on Tokio's
//! blocking pool, as `object_render_endpoint` does, so seconds of render work
//! never stall the async workers that serve ingest and SSE.

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};

pub(crate) async fn respond_from_blocking<Work>(task_label: &'static str, work: Work) -> Response
where
    Work: FnOnce() -> Response + Send + 'static,
{
    match tokio::task::spawn_blocking(work).await {
        Ok(response) => response,
        Err(join_error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("{task_label} task failed: {join_error}"),
        )
            .into_response(),
    }
}
