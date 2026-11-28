//! The relay Worker's HTTP API, built and parsed in Rust so the shell only
//! moves bytes: it sends `FieldRelayHttpRequest` (prefix the relay base URL
//! to `path`, add `Authorization: Bearer` when `bearer_token` is set, send
//! `json_body` as `application/json`) and hands the status code and body
//! text to the matching `relay_parse_*` function.
//!
//! Bodies and paths are `minimappr_relay_wire::relay_http_api`, the same
//! types the Worker (`field-relay-worker/src/http_routes.rs`) deserializes.
//! A joiner's resolve request carries only the lookup half of the typed
//! code; the secret half never leaves `FieldRelayLink`.

use minimappr_relay_wire::relay_http_api::{
    connect_path, decode_hex, encode_hex, issue_join_code_path, revoke_join_code_path, CreateRelaySessionRequest,
    CreateRelaySessionResponse, IssuedJoinCodeLookup, RelayApiErrorBody, ResolveJoinCodeRequest, ResolveJoinCodeResponse,
    CONNECT_QUERY_PEER_ID, CONNECT_QUERY_RESUME_TOKEN, CONNECT_QUERY_ROLE_TOKEN, CREATE_SESSION_PATH, HEALTH_PATH,
    RESOLVE_JOIN_CODE_PATH,
};
use minimappr_relay_wire::RelayRole;
use minimappr_transport::FieldJoinCode;
use serde::de::DeserializeOwned;

use crate::error::FieldFfiError;
use crate::lan_envelope::SESSION_ID_LENGTH_BYTES;
use crate::relay_link_types::FieldRelayConnectParameters;

const HTTP_METHOD_GET: &str = "GET";
const HTTP_METHOD_POST: &str = "POST";
const HTTP_METHOD_DELETE: &str = "DELETE";
const HTTP_SUCCESS_STATUS_RANGE: std::ops::Range<u16> = 200..300;

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldRelayHttpRequest {
    pub method: String,
    /// Path (and no query) to append to the relay base URL.
    pub path: String,
    pub bearer_token: Option<String>,
    pub json_body: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldIssuedJoinCodeLookup {
    /// The Worker's half of the code; pass to `host_install_join_code`.
    pub lookup_code: String,
    pub expires_at_unix_ms: u64,
}

/// Host: what `POST /v1/sessions` returned. Keep `host_token` private to
/// the host (it issues and revokes codes and connects as host).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldRelaySessionRegistration {
    pub relay_session_name: String,
    pub host_token: String,
    pub node_token: String,
    pub viewer_token: String,
    pub session_expires_at_unix_ms: u64,
    pub join_code: Option<FieldIssuedJoinCodeLookup>,
}

/// Joiner: what `POST /v1/join` returned for the typed code's lookup half.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldResolvedJoinCode {
    pub relay_session_name: String,
    /// 16 bytes: pass to `FieldRelayLink::new_joiner` and `FieldDeviceSetup`.
    pub field_session_id: Vec<u8>,
    /// Per-joiner node token for the connect URL.
    pub role_token: String,
}

fn relay_link_error(detail: impl Into<String>) -> FieldFfiError {
    FieldFfiError::RelayLink { detail: detail.into() }
}

fn to_json(body: &impl serde::Serialize) -> Result<String, FieldFfiError> {
    serde_json::to_string(body).map_err(|error| relay_link_error(format!("encode request body: {error}")))
}

/// Non-2xx: the Worker's `{"error": ..}` text (or the raw body) with the status.
fn parse_success_body<T: DeserializeOwned>(status_code: u16, body: &str) -> Result<T, FieldFfiError> {
    if !HTTP_SUCCESS_STATUS_RANGE.contains(&status_code) {
        let message = serde_json::from_str::<RelayApiErrorBody>(body).map(|error| error.error).unwrap_or_else(|_| body.to_owned());
        return Err(relay_link_error(format!("relay HTTP {status_code}: {message}")));
    }
    serde_json::from_str(body).map_err(|error| relay_link_error(format!("relay response body: {error}")))
}

fn parse_join_code(typed_join_code: &str) -> Result<FieldJoinCode, FieldFfiError> {
    FieldJoinCode::parse(typed_join_code).map_err(|error| FieldFfiError::InvalidArgument { detail: format!("join code: {error}") })
}

fn issued_lookup(lookup: IssuedJoinCodeLookup) -> FieldIssuedJoinCodeLookup {
    FieldIssuedJoinCodeLookup { lookup_code: lookup.lookup_code, expires_at_unix_ms: lookup.expires_at_unix_ms }
}

/// `POST /v1/sessions`, registering the host's Field session id.
#[uniffi::export]
pub fn relay_create_session_request(session_id: Vec<u8>, issue_join_code: bool) -> Result<FieldRelayHttpRequest, FieldFfiError> {
    if session_id.len() != SESSION_ID_LENGTH_BYTES || session_id.iter().all(|byte| *byte == 0) {
        return Err(FieldFfiError::InvalidArgument { detail: format!("session id must be {SESSION_ID_LENGTH_BYTES} non-zero bytes") });
    }
    let body = CreateRelaySessionRequest { field_session_id_hex: encode_hex(&session_id), issue_join_code };
    Ok(FieldRelayHttpRequest { method: HTTP_METHOD_POST.into(), path: CREATE_SESSION_PATH.into(), bearer_token: None, json_body: Some(to_json(&body)?) })
}

#[uniffi::export]
pub fn relay_parse_create_session_response(status_code: u16, body: String) -> Result<FieldRelaySessionRegistration, FieldFfiError> {
    let response: CreateRelaySessionResponse = parse_success_body(status_code, &body)?;
    Ok(FieldRelaySessionRegistration {
        relay_session_name: response.relay_session_name,
        host_token: response.host_token,
        node_token: response.node_token,
        viewer_token: response.viewer_token,
        session_expires_at_unix_ms: response.session_expires_at_unix_ms,
        join_code: response.join_code.map(issued_lookup),
    })
}

/// Host: a fresh lookup code (after the old one exhausted or expired).
#[uniffi::export]
pub fn relay_issue_join_code_request(relay_session_name: String, host_token: String) -> FieldRelayHttpRequest {
    FieldRelayHttpRequest {
        method: HTTP_METHOD_POST.into(),
        path: issue_join_code_path(&relay_session_name),
        bearer_token: Some(host_token),
        json_body: None,
    }
}

#[uniffi::export]
pub fn relay_parse_issued_join_code_response(status_code: u16, body: String) -> Result<FieldIssuedJoinCodeLookup, FieldFfiError> {
    parse_success_body::<IssuedJoinCodeLookup>(status_code, &body).map(issued_lookup)
}

/// Host: retire a lookup code (expect 204).
#[uniffi::export]
pub fn relay_revoke_join_code_request(lookup_code: String, host_token: String) -> FieldRelayHttpRequest {
    FieldRelayHttpRequest {
        method: HTTP_METHOD_DELETE.into(),
        path: revoke_join_code_path(&lookup_code),
        bearer_token: Some(host_token),
        json_body: None,
    }
}

/// Joiner: `POST /v1/join` with the typed code's lookup half only.
#[uniffi::export]
pub fn relay_resolve_join_code_request(typed_join_code: String) -> Result<FieldRelayHttpRequest, FieldFfiError> {
    let code = parse_join_code(&typed_join_code)?;
    let body = ResolveJoinCodeRequest { lookup_code: code.lookup_code, requested_role: RelayRole::Node };
    Ok(FieldRelayHttpRequest { method: HTTP_METHOD_POST.into(), path: RESOLVE_JOIN_CODE_PATH.into(), bearer_token: None, json_body: Some(to_json(&body)?) })
}

/// 404: unknown code, 410: expired, 429: the code's resolve budget is spent.
#[uniffi::export]
pub fn relay_parse_resolve_join_code_response(status_code: u16, body: String) -> Result<FieldResolvedJoinCode, FieldFfiError> {
    let response: ResolveJoinCodeResponse = parse_success_body(status_code, &body)?;
    let field_session_id = decode_hex(&response.field_session_id_hex)
        .filter(|bytes| bytes.len() == SESSION_ID_LENGTH_BYTES)
        .ok_or_else(|| relay_link_error("relay returned a malformed field session id"))?;
    Ok(FieldResolvedJoinCode { relay_session_name: response.relay_session_name, field_session_id, role_token: response.role_token })
}

/// `GET /v1/health` (expect 200): the cellular pre-flight.
#[uniffi::export]
pub fn relay_health_request() -> FieldRelayHttpRequest {
    FieldRelayHttpRequest { method: HTTP_METHOD_GET.into(), path: HEALTH_PATH.into(), bearer_token: None, json_body: None }
}

/// Path and query of the WebSocket upgrade, to append to the relay base URL
/// with `http(s)://` swapped for `ws(s)://`. Call again before every
/// reconnect: the resume token rotates on every accepted connect.
#[uniffi::export]
pub fn relay_connect_path_and_query(relay_session_name: String, role_token: String, connect_parameters: FieldRelayConnectParameters) -> String {
    let mut path_and_query = format!(
        "{}?{CONNECT_QUERY_PEER_ID}={}&{CONNECT_QUERY_ROLE_TOKEN}={}",
        connect_path(&percent_encode_query_value(&relay_session_name)),
        connect_parameters.peer_id,
        percent_encode_query_value(&role_token)
    );
    if let Some(resume_token) = connect_parameters.resume_token {
        path_and_query.push_str(&format!("&{CONNECT_QUERY_RESUME_TOKEN}={}", percent_encode_query_value(&resume_token)));
    }
    path_and_query
}

/// Canonical `LOOKUP-SECRET` display form of a typed code (any case,
/// spaces or dashes); fails on a malformed code before any network call.
#[uniffi::export]
pub fn normalize_typed_join_code(typed_join_code: String) -> Result<String, FieldFfiError> {
    parse_join_code(&typed_join_code).map(|code| code.display_text())
}

/// Worker tokens and names are lowercase hex today; encoding anyway keeps
/// the URL well-formed if that ever changes.
fn percent_encode_query_value(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => char::from(byte).to_string(),
            other => format!("%{other:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_request_carries_only_the_lookup_half() {
        let request = relay_resolve_join_code_request("k7qx 731904".into()).unwrap();
        let body = request.json_body.unwrap();
        assert_eq!(request.path, RESOLVE_JOIN_CODE_PATH);
        assert!(body.contains("\"lookup_code\":\"K7QX\"") && body.contains("\"requested_role\":\"node\""), "{body}");
        assert!(!body.contains("731904"));
    }

    #[test]
    fn create_session_round_trips_through_the_worker_types() {
        let request = relay_create_session_request(vec![0xAB; 16], true).unwrap();
        let decoded: CreateRelaySessionRequest = serde_json::from_str(&request.json_body.unwrap()).unwrap();
        assert_eq!(decoded.field_session_id_hex, "ab".repeat(16));
        let response = CreateRelaySessionResponse {
            relay_session_name: "name".into(),
            host_token: "h".into(),
            node_token: "n".into(),
            viewer_token: "v".into(),
            session_expires_at_unix_ms: 9,
            join_code: Some(IssuedJoinCodeLookup { lookup_code: "K7QX".into(), expires_at_unix_ms: 5 }),
        };
        let registration = relay_parse_create_session_response(200, serde_json::to_string(&response).unwrap()).unwrap();
        assert_eq!(registration.join_code.unwrap().lookup_code, "K7QX");
        assert!(relay_create_session_request(vec![0; 16], true).is_err());
    }

    #[test]
    fn error_statuses_surface_the_worker_message() {
        let error = relay_parse_resolve_join_code_response(404, r#"{"error":"unknown join code"}"#.into()).unwrap_err();
        assert_eq!(error, FieldFfiError::RelayLink { detail: "relay HTTP 404: unknown join code".into() });
    }

    #[test]
    fn connect_path_includes_the_resume_token_only_when_present() {
        let fresh = relay_connect_path_and_query("abc".into(), "t0k".into(), FieldRelayConnectParameters { peer_id: 7, resume_token: None });
        assert_eq!(fresh, "/v1/relay/abc/connect?peer=7&token=t0k");
        let resumed = relay_connect_path_and_query("abc".into(), "t".into(), FieldRelayConnectParameters { peer_id: 7, resume_token: Some("r+1".into()) });
        assert!(resumed.ends_with("&resume=r%2B1"), "{resumed}");
        assert_eq!(normalize_typed_join_code("k7qx731904".into()).unwrap(), "K7QX-731904");
    }
}
