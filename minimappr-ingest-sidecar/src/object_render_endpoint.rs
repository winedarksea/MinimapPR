//! `POST /api/v1/capture/render/object-extraction`: offline multi-source LCMV
//! extraction (`minimappr_core::object_render`) for `object_render_backend =
//! rust_sidecar`.
//!
//! File-path IPC like the other capture render endpoints: the Python client
//! writes raw little-endian arrays (signals f32 channel-major, per-frame
//! source positions f64 source-major) into a temporary directory and the
//! endpoint writes stems and residual next to them. The extraction runs on the
//! blocking pool so ingest handlers are never stalled. Errors are explicit
//! HTTP statuses; the client never substitutes the Python extractor.
//!
//! Security: the sidecar listens on all interfaces (firmware nodes POST to
//! it), and this route reads and writes caller-named paths. It therefore only
//! serves loopback peers (the co-located Python client), refuses non-regular
//! input files (e.g. `/dev/zero` would exhaust memory) and checks sizes from
//! metadata before reading.

use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use axum::extract::ConnectInfo;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use minimappr_core::object_render::{
    extract_objects, ExtractionSource, ObjectExtractionParameters, ObjectExtractionRequest, ObjectRenderError,
};
use serde::Deserialize;

pub(crate) const OBJECT_EXTRACTION_ENDPOINT: &str = "/api/v1/capture/render/object-extraction";

const FLOAT32_BYTES: usize = 4;
const FLOAT64_BYTES: usize = 8;

#[derive(Debug, Deserialize)]
pub(crate) struct ObjectExtractionSourceWire {
    source_id: String,
    sample_spans: Vec<[i64; 2]>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ObjectExtractionFileRequest {
    input_signals_path: PathBuf,
    source_positions_path: PathBuf,
    output_stems_path: PathBuf,
    output_residual_path: PathBuf,
    channel_count: usize,
    sample_count: usize,
    sample_rate_hz: u32,
    microphone_positions_m: Vec<[f64; 3]>,
    sources: Vec<ObjectExtractionSourceWire>,
    parameters: ObjectExtractionParameters,
}

#[derive(Debug)]
enum EndpointError {
    Forbidden(String),
    BadRequest(String),
    Unprocessable(String),
    Internal(String),
}

impl IntoResponse for EndpointError {
    fn into_response(self) -> Response {
        let (status, detail) = match self {
            Self::Forbidden(detail) => (StatusCode::FORBIDDEN, detail),
            Self::BadRequest(detail) => (StatusCode::BAD_REQUEST, detail),
            Self::Unprocessable(detail) => (StatusCode::UNPROCESSABLE_ENTITY, detail),
            Self::Internal(detail) => (StatusCode::INTERNAL_SERVER_ERROR, detail),
        };
        (status, Json(serde_json::json!({ "detail": detail }))).into_response()
    }
}

impl From<ObjectRenderError> for EndpointError {
    fn from(error: ObjectRenderError) -> Self {
        match error {
            ObjectRenderError::InvalidInput(_) => Self::BadRequest(error.to_string()),
            ObjectRenderError::Numerical(_) => Self::Unprocessable(error.to_string()),
        }
    }
}

fn read_exact_little_endian(path: &Path, expected_values: usize, value_bytes: usize) -> Result<Vec<u8>, EndpointError> {
    let expected_bytes = expected_values
        .checked_mul(value_bytes)
        .ok_or_else(|| EndpointError::BadRequest("requested array size overflows".to_string()))?;
    let mut file =
        std::fs::File::open(path).map_err(|error| EndpointError::BadRequest(format!("open {}: {error}", path.display())))?;
    let metadata = file
        .metadata()
        .map_err(|error| EndpointError::BadRequest(format!("stat {}: {error}", path.display())))?;
    if !metadata.is_file() {
        return Err(EndpointError::BadRequest(format!("{} is not a regular file", path.display())));
    }
    if metadata.len() != expected_bytes as u64 {
        return Err(EndpointError::BadRequest(format!(
            "{} does not hold {expected_values} values of {value_bytes} bytes",
            path.display()
        )));
    }
    let mut bytes = Vec::with_capacity(expected_bytes);
    file.by_ref()
        .take(expected_bytes as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| EndpointError::BadRequest(format!("read {}: {error}", path.display())))?;
    if bytes.len() != expected_bytes {
        return Err(EndpointError::BadRequest(format!("{} changed size while reading", path.display())));
    }
    Ok(bytes)
}

fn checked_array_len(first: usize, second: usize) -> Result<usize, EndpointError> {
    first
        .checked_mul(second)
        .ok_or_else(|| EndpointError::BadRequest("requested array size overflows".to_string()))
}

fn build_core_request(request: ObjectExtractionFileRequest) -> Result<ObjectExtractionRequest, EndpointError> {
    let signal_bytes = read_exact_little_endian(
        &request.input_signals_path,
        checked_array_len(request.channel_count, request.sample_count)?,
        FLOAT32_BYTES,
    )?;
    let samples: Vec<f32> = signal_bytes
        .chunks_exact(FLOAT32_BYTES)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
        .collect();
    let microphone_signals: Vec<Vec<f32>> = if request.sample_count == 0 {
        vec![Vec::new(); request.channel_count]
    } else {
        samples.chunks_exact(request.sample_count).map(<[f32]>::to_vec).collect()
    };
    let frame_count = frame_count_for(&request.parameters, request.sample_count);
    let position_bytes = read_exact_little_endian(
        &request.source_positions_path,
        checked_array_len(checked_array_len(request.sources.len(), frame_count)?, 3)?,
        FLOAT64_BYTES,
    )?;
    let coordinates: Vec<f64> = position_bytes
        .chunks_exact(FLOAT64_BYTES)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("8-byte chunk")))
        .collect();
    let sources = request
        .sources
        .into_iter()
        .enumerate()
        .map(|(index, source)| ExtractionSource {
            source_id: source.source_id,
            sample_spans: source.sample_spans,
            positions_per_frame: coordinates[index * frame_count * 3..(index + 1) * frame_count * 3]
                .chunks_exact(3)
                .map(|xyz| [xyz[0], xyz[1], xyz[2]])
                .collect(),
        })
        .collect();
    Ok(ObjectExtractionRequest {
        sample_rate_hz: request.sample_rate_hz,
        microphone_positions_node_local_m: request.microphone_positions_m,
        microphone_signals,
        sources,
        parameters: request.parameters,
    })
}

/// Frame count of the core's grid; invalid size/hop is rejected later by the core itself.
fn frame_count_for(parameters: &ObjectExtractionParameters, sample_count: usize) -> usize {
    minimappr_core::object_render::stft_wola::StftFrameGrid::new(parameters.stft_size, parameters.stft_hop, sample_count)
        .map(|grid| grid.frame_count())
        .unwrap_or(0)
}

fn write_little_endian_rows(path: &Path, rows: &[Vec<f32>]) -> Result<(), EndpointError> {
    let mut bytes = Vec::with_capacity(rows.iter().map(Vec::len).sum::<usize>() * FLOAT32_BYTES);
    for row in rows {
        for value in row {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).map_err(|error| EndpointError::Internal(format!("write {}: {error}", path.display())))
}

fn run_extraction(request: ObjectExtractionFileRequest) -> Result<serde_json::Value, EndpointError> {
    let output_stems_path = request.output_stems_path.clone();
    let output_residual_path = request.output_residual_path.clone();
    let core_request = build_core_request(request)?;
    let output = extract_objects(&core_request)?;
    write_little_endian_rows(&output_stems_path, &output.stems)?;
    write_little_endian_rows(&output_residual_path, &output.residual_microphone_signals)?;
    Ok(serde_json::json!({ "report": output.report }))
}

/// Only the co-located Python client may name filesystem paths; a missing peer
/// address (router not served with connect info) is refused, not trusted.
fn require_loopback_peer(peer: Option<SocketAddr>) -> Result<(), EndpointError> {
    match peer {
        Some(address) if address.ip().is_loopback() => Ok(()),
        _ => Err(EndpointError::Forbidden(
            "object extraction reads and writes server paths and is served to loopback clients only".to_string(),
        )),
    }
}

pub(crate) async fn object_extraction_endpoint(
    connect_info: Option<ConnectInfo<SocketAddr>>,
    Json(request): Json<ObjectExtractionFileRequest>,
) -> Response {
    if let Err(error) = require_loopback_peer(connect_info.map(|ConnectInfo(address)| address)) {
        return error.into_response();
    }
    match tokio::task::spawn_blocking(move || run_extraction(request)).await {
        Ok(Ok(body)) => (StatusCode::OK, Json(body)).into_response(),
        Ok(Err(error)) => error.into_response(),
        Err(join_error) => EndpointError::Internal(format!("object extraction task failed: {join_error}")).into_response(),
    }
}

#[cfg(test)]
#[path = "object_render_endpoint_tests.rs"]
mod tests;
