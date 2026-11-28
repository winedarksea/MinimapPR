use std::{collections::BTreeMap, process::Stdio, time::Duration};

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::timeout,
};
use tracing::warn;

use crate::classifier_helper_protocol::{
    negotiate_classifier_helper_response, ClassifierHelperRequestOptions,
    ClassifierHelperResponseV2Fields, NegotiatedClassifierHelperOutput,
    CLASSIFIER_HELPER_PROTOCOL_VERSION_V1,
};

const _CLASSIFIER_HELPER_TIMEOUT: Duration = Duration::from_secs(120);
const CLASSIFIER_HELPER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
pub struct AuthoritativeClassification {
    pub label: String,
    pub label_confidence: f32,
    pub scores: BTreeMap<String, f32>,
    /// JSON-safe feature bag from the helper (ensemble breakdown, drone_head:*
    /// scores, etc). Passed through opaquely — Rust never inspects it.
    pub features: Option<serde_json::Value>,
    /// Pooling the helper applied and its per-segment rows (protocol v2,
    /// `classifier_helper_protocol.rs`); a v1 helper reads as mean, no rows.
    /// Read once plan 1D/1E publish segment rows.
    #[allow(dead_code)]
    pub helper_output: NegotiatedClassifierHelperOutput,
}

#[derive(Debug, Serialize)]
struct ClassifierRequest<'a> {
    request_id: u64,
    pcm16le_b64: &'a str,
    sample_rate_hz: u32,
    /// v2 fields; `None` keeps the request byte-identical to v1.
    #[serde(flatten)]
    options: Option<&'a ClassifierHelperRequestOptions>,
}

#[derive(Debug, Deserialize)]
struct ClassifierResponse {
    request_id: u64,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    label_confidence: Option<f32>,
    #[serde(default)]
    scores: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    features: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<String>,
    #[serde(flatten)]
    v2_fields: ClassifierHelperResponseV2Fields,
}

struct ClassifierBridge {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

pub struct ManifestClassificationAnnotator {
    command_argv: Vec<String>,
    bridge: Option<ClassifierBridge>,
    next_request_id: u64,
}

impl ManifestClassificationAnnotator {
    pub fn from_command_json(command_json: Option<&str>) -> Result<Option<Self>, String> {
        let Some(raw_command_json) = command_json else {
            return Ok(None);
        };
        if raw_command_json.trim().is_empty() {
            return Ok(None);
        }
        let command_argv: Vec<String> = serde_json::from_str(raw_command_json)
            .map_err(|error| format!("invalid sidecar classifier command json: {error}"))?;
        if command_argv.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            command_argv,
            bridge: None,
            next_request_id: 1,
        }))
    }

    pub async fn classify_render(
        &mut self,
        pcm16le_bytes: &[u8],
        sample_rate_hz: u32,
    ) -> Result<Option<AuthoritativeClassification>, String> {
        self.classify_render_with_options(pcm16le_bytes, sample_rate_hz, None)
            .await
    }

    /// `options` = protocol v2 request fields (plan 1D/1E); `None` sends v1.
    pub async fn classify_render_with_options(
        &mut self,
        pcm16le_bytes: &[u8],
        sample_rate_hz: u32,
        options: Option<&ClassifierHelperRequestOptions>,
    ) -> Result<Option<AuthoritativeClassification>, String> {
        let requested_protocol_version = options.map_or(
            CLASSIFIER_HELPER_PROTOCOL_VERSION_V1,
            |request_options| request_options.protocol_version,
        );
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        let pcm16le_b64 = BASE64.encode(pcm16le_bytes);
        let response_result =
            {
                let bridge = self.ensure_bridge().await?;
                let request = serde_json::to_string(&ClassifierRequest {
                    request_id,
                    pcm16le_b64: &pcm16le_b64,
                    sample_rate_hz,
                    options,
                })
                .map_err(|error| format!("failed to serialize classifier request: {error}"))?;

                timeout(_CLASSIFIER_HELPER_TIMEOUT, async {
                    bridge
                        .stdin
                        .write_all(request.as_bytes())
                        .await
                        .map_err(|error| format!("failed to write classifier request: {error}"))?;
                    bridge.stdin.write_all(b"\n").await.map_err(|error| {
                        format!("failed to terminate classifier request: {error}")
                    })?;
                    bridge
                        .stdin
                        .flush()
                        .await
                        .map_err(|error| format!("failed to flush classifier request: {error}"))?;

                    let mut response_line = String::new();
                    let read_count = bridge
                        .stdout
                        .read_line(&mut response_line)
                        .await
                        .map_err(|error| format!("failed to read classifier response: {error}"))?;
                    if read_count == 0 {
                        return Err("classifier helper closed stdout unexpectedly".to_string());
                    }
                    Self::parse_response(request_id, requested_protocol_version, &response_line)
                })
                .await
                .map_err(|_| "classifier helper timed out".to_string())?
            };

        if response_result.is_err() {
            self.bridge = None;
        }
        response_result
    }

    async fn ensure_bridge(&mut self) -> Result<&mut ClassifierBridge, String> {
        if let Some(existing_bridge) = self.bridge.take() {
            match Self::bridge_is_running(existing_bridge).await {
                Ok(active_bridge) => {
                    self.bridge = Some(active_bridge);
                }
                Err(error) => {
                    warn!(error = %error, "Classifier helper bridge exited; respawning");
                }
            }
        }
        if self.bridge.is_none() {
            self.bridge = Some(Self::spawn_bridge(&self.command_argv).await?);
        }
        self.bridge
            .as_mut()
            .ok_or_else(|| "classifier helper bridge is unavailable".to_string())
    }

    async fn bridge_is_running(mut bridge: ClassifierBridge) -> Result<ClassifierBridge, String> {
        match bridge
            .child
            .try_wait()
            .map_err(|error| format!("failed to inspect classifier helper process: {error}"))?
        {
            None => Ok(bridge),
            Some(status) => Err(format!("classifier helper exited with status {status}")),
        }
    }

    async fn spawn_bridge(command_argv: &[String]) -> Result<ClassifierBridge, String> {
        let executable = command_argv
            .first()
            .ok_or_else(|| "classifier helper command is empty".to_string())?;
        let mut child = Command::new(executable)
            .args(command_argv.iter().skip(1))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("failed to spawn classifier helper: {error}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "classifier helper did not expose stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "classifier helper did not expose stdout".to_string())?;
        Ok(ClassifierBridge {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    /// Close the helper's stdin and wait for its normal Python cleanup path.
    ///
    /// The helper owns BirdNET's multiprocessing session. EOF takes it through
    /// its `finally: classifier.close()` block, which unlinks semaphore and
    /// shared-memory resources. Killing the helper directly bypasses that
    /// cleanup and leaves resource_tracker warnings at server shutdown.
    pub async fn shutdown(&mut self) {
        let Some(bridge) = self.bridge.take() else {
            return;
        };
        let ClassifierBridge {
            mut child,
            stdin,
            stdout,
        } = bridge;
        drop(stdin);
        drop(stdout);

        match timeout(CLASSIFIER_HELPER_SHUTDOWN_TIMEOUT, child.wait()).await {
            Ok(Ok(status)) if status.success() => {}
            Ok(Ok(status)) => {
                warn!(%status, "classifier helper exited unsuccessfully during shutdown");
            }
            Ok(Err(error)) => {
                warn!(%error, "failed to wait for classifier helper during shutdown");
            }
            Err(_) => {
                warn!("classifier helper did not exit after stdin close; terminating it");
                if let Err(error) = child.start_kill() {
                    warn!(%error, "failed to terminate classifier helper after shutdown timeout");
                }
                if let Err(error) = child.wait().await {
                    warn!(%error, "failed to reap classifier helper after shutdown timeout");
                }
            }
        }
    }

    fn parse_response(
        request_id: u64,
        requested_protocol_version: u32,
        response_line: &str,
    ) -> Result<Option<AuthoritativeClassification>, String> {
        let response: ClassifierResponse = serde_json::from_str(response_line.trim())
            .map_err(|error| format!("invalid classifier response: {error}"))?;
        if response.request_id != request_id {
            return Err(format!(
                "classifier response id mismatch: expected {request_id}, got {}",
                response.request_id
            ));
        }
        if let Some(error) = response.error {
            return Err(error);
        }
        let helper_output =
            negotiate_classifier_helper_response(requested_protocol_version, response.v2_fields)?;
        let Some(label) = response.label.map(|value| value.trim().to_string()) else {
            return Ok(None);
        };
        if label.is_empty() {
            return Ok(None);
        }
        Ok(Some(AuthoritativeClassification {
            label,
            label_confidence: response.label_confidence.unwrap_or(0.0).clamp(0.0, 1.0),
            scores: response.scores.unwrap_or_default(),
            features: response.features,
            helper_output,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_request_serializes_inline_pcm_bytes() {
        let encoded_pcm = BASE64.encode([0_u8, 1, 2, 3]);
        let request = serde_json::to_value(ClassifierRequest {
            request_id: 42,
            pcm16le_b64: &encoded_pcm,
            sample_rate_hz: 16_000,
            options: None,
        })
        .expect("request should serialize");

        assert_eq!(request["request_id"], 42);
        assert_eq!(request["sample_rate_hz"], 16_000);
        assert_eq!(request["pcm16le_b64"], encoded_pcm);
        assert!(request.get("pcm16le_path").is_none());
        // No options: exactly the v1 keys.
        assert_eq!(request.as_object().unwrap().len(), 3);
    }

    #[test]
    fn v2_options_flatten_into_the_request_and_responses_negotiate() {
        let options = ClassifierHelperRequestOptions::when_needed(
            minimappr_core::detector_families::ClassifierScorePooling::MaxOverFrames,
            false,
            None,
            None,
            None,
        )
        .unwrap();
        let request = serde_json::to_value(ClassifierRequest {
            request_id: 1,
            pcm16le_b64: "",
            sample_rate_hz: 48_000,
            options: Some(&options),
        })
        .unwrap();
        assert_eq!(request["protocol_version"], 2);
        assert_eq!(request["score_pooling"], "max_over_frames");

        let v1_answer = r#"{"request_id": 1, "label": "Robin", "label_confidence": 0.5, "scores": {}}"#;
        let parsed = ManifestClassificationAnnotator::parse_response(1, 2, v1_answer)
            .unwrap()
            .unwrap();
        assert_eq!(parsed.helper_output, NegotiatedClassifierHelperOutput::default());
        let rows_in_v1 = r#"{"request_id": 1, "label": "Robin", "segment_rows": []}"#;
        assert!(ManifestClassificationAnnotator::parse_response(1, 2, rows_in_v1).is_err());
    }
}
