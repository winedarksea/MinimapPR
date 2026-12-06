use std::{collections::BTreeMap, process::Stdio, time::Duration};

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::timeout,
};
use minimappr_core::pcm_sample_codec::PcmSampleEncoding;
use tracing::warn;

#[path = "classifier_helper_sample_encoding.rs"]
mod classifier_helper_sample_encoding;
use classifier_helper_sample_encoding::{
    classifier_helper_wire_audio, parse_capabilities_response, ClassifierHelperCapabilitiesQuery,
    ClassifierHelperSampleEncodingSupport,
};

use crate::classifier_helper_protocol::{
    negotiate_classifier_helper_response, ClassifierHelperRequestOptions,
    ClassifierHelperResponseV2Fields, NegotiatedClassifierHelperOutput,
    CLASSIFIER_HELPER_PROTOCOL_VERSION_V1,
};

const CLASSIFIER_HELPER_REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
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
    /// The rows are published as `birdnet.segment_rows`.
    pub helper_output: NegotiatedClassifierHelperOutput,
}

#[derive(Debug, Serialize)]
struct ClassifierRequest<'a> {
    request_id: u64,
    /// pcm16le audio (the v1 key; absent when `sample_encoding` is sent).
    #[serde(skip_serializing_if = "Option::is_none")]
    pcm16le_b64: Option<&'a str>,
    /// Non-pcm16le audio (plan 4E), only to a helper that listed the encoding.
    #[serde(skip_serializing_if = "Option::is_none")]
    sample_encoding: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    samples_b64: Option<&'a str>,
    sample_rate_hz: u32,
    /// v2 fields; `None` keeps the request byte-identical to v1.
    #[serde(flatten)]
    options: Option<&'a ClassifierHelperRequestOptions>,
}

impl<'a> ClassifierRequest<'a> {
    fn new(
        request_id: u64,
        wire_encoding: PcmSampleEncoding,
        audio_b64: &'a str,
        sample_rate_hz: u32,
        options: Option<&'a ClassifierHelperRequestOptions>,
    ) -> Self {
        let legacy_pcm16 = wire_encoding == PcmSampleEncoding::Pcm16Le;
        Self {
            request_id,
            pcm16le_b64: legacy_pcm16.then_some(audio_b64),
            sample_encoding: (!legacy_pcm16).then_some(wire_encoding.wire_name()),
            samples_b64: (!legacy_pcm16).then_some(audio_b64),
            sample_rate_hz,
            options,
        }
    }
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
    /// Asked once per helper process, before its first non-pcm16le render.
    sample_encoding_support: Option<ClassifierHelperSampleEncodingSupport>,
    /// Set when an exchange timed out: the helper is hung and gets killed
    /// rather than offered the EOF cleanup path.
    timed_out: bool,
}

impl ClassifierBridge {
    /// One request line out, one response line back.
    async fn exchange_line(&mut self, request_line: &str) -> Result<String, String> {
        self.stdin
            .write_all(request_line.as_bytes())
            .await
            .map_err(|error| format!("failed to write classifier request: {error}"))?;
        self.stdin
            .write_all(b"\n")
            .await
            .map_err(|error| format!("failed to terminate classifier request: {error}"))?;
        self.stdin
            .flush()
            .await
            .map_err(|error| format!("failed to flush classifier request: {error}"))?;
        let mut response_line = String::new();
        let read_count = self
            .stdout
            .read_line(&mut response_line)
            .await
            .map_err(|error| format!("failed to read classifier response: {error}"))?;
        if read_count == 0 {
            return Err("classifier helper closed stdout unexpectedly".to_string());
        }
        Ok(response_line)
    }

    async fn exchange_line_within(
        &mut self,
        request_line: &str,
        request_timeout: Duration,
    ) -> Result<String, String> {
        match timeout(request_timeout, self.exchange_line(request_line)).await {
            Ok(result) => result,
            Err(_) => {
                self.timed_out = true;
                Err("classifier helper timed out".to_string())
            }
        }
    }

    /// Ends a failed helper before a replacement spawns. A hung helper is
    /// killed and reaped here, so it cannot linger beside its replacement;
    /// any other failure gets EOF and the shutdown grace in the background,
    /// keeping BirdNET's shared-memory cleanup.
    async fn retire_after_failure(mut self) {
        if self.timed_out {
            warn!("classifier helper hung; killing it before respawn");
            if let Err(error) = self.child.kill().await {
                warn!(%error, "failed to kill hung classifier helper");
            }
            return;
        }
        tokio::spawn(self.close_and_wait());
    }

    /// Close stdin and wait for the helper's normal cleanup, killing it only
    /// if it does not exit within the shutdown grace.
    async fn close_and_wait(self) {
        let Self {
            mut child,
            stdin,
            stdout,
            ..
        } = self;
        drop(stdin);
        drop(stdout);
        match timeout(CLASSIFIER_HELPER_SHUTDOWN_TIMEOUT, child.wait()).await {
            Ok(Ok(status)) if status.success() => {}
            Ok(Ok(status)) => {
                warn!(%status, "classifier helper exited unsuccessfully after stdin close");
            }
            Ok(Err(error)) => {
                warn!(%error, "failed to wait for classifier helper after stdin close");
            }
            Err(_) => {
                warn!("classifier helper did not exit after stdin close; terminating it");
                if let Err(error) = child.kill().await {
                    warn!(%error, "failed to terminate classifier helper after shutdown timeout");
                }
            }
        }
    }
}

pub struct ManifestClassificationAnnotator {
    command_argv: Vec<String>,
    bridge: Option<ClassifierBridge>,
    next_request_id: u64,
    request_timeout: Duration,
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
            request_timeout: CLASSIFIER_HELPER_REQUEST_TIMEOUT,
        }))
    }

    /// `options` = protocol v2 request fields (event clips, plan 1E); `None`
    /// sends v1 (the survey render). `render_encoding` =
    /// `classifier_render.sample_format` of `render_bytes`.
    pub async fn classify_render_with_options(
        &mut self,
        render_bytes: &[u8],
        render_encoding: PcmSampleEncoding,
        sample_rate_hz: u32,
        options: Option<&ClassifierHelperRequestOptions>,
    ) -> Result<Option<AuthoritativeClassification>, String> {
        let response_result = self
            .exchange_classification(render_bytes, render_encoding, sample_rate_hz, options)
            .await;
        if response_result.is_err() {
            if let Some(failed_bridge) = self.bridge.take() {
                failed_bridge.retire_after_failure().await;
            }
        }
        response_result
    }

    async fn exchange_classification(
        &mut self,
        render_bytes: &[u8],
        render_encoding: PcmSampleEncoding,
        sample_rate_hz: u32,
        options: Option<&ClassifierHelperRequestOptions>,
    ) -> Result<Option<AuthoritativeClassification>, String> {
        let requested_protocol_version = options.map_or(
            CLASSIFIER_HELPER_PROTOCOL_VERSION_V1,
            |request_options| request_options.protocol_version,
        );
        self.ensure_bridge().await?;
        let request_timeout = self.request_timeout;
        // Disjoint field borrows: the bridge and the request-id counter.
        let next_request_id = &mut self.next_request_id;
        let mut take_request_id = || {
            let request_id = *next_request_id;
            *next_request_id = next_request_id.saturating_add(1);
            request_id
        };
        let bridge = self
            .bridge
            .as_mut()
            .ok_or_else(|| "classifier helper bridge is unavailable".to_string())?;
        if render_encoding != PcmSampleEncoding::Pcm16Le && bridge.sample_encoding_support.is_none() {
            let capabilities_request_id = take_request_id();
            let query = serde_json::to_string(&ClassifierHelperCapabilitiesQuery::new(
                capabilities_request_id,
            ))
            .map_err(|error| format!("failed to serialize classifier capabilities query: {error}"))?;
            let response_line = bridge.exchange_line_within(&query, request_timeout).await?;
            bridge.sample_encoding_support =
                Some(parse_capabilities_response(capabilities_request_id, &response_line)?);
        }
        let request_id = take_request_id();
        let wire_audio = classifier_helper_wire_audio(
            render_bytes,
            render_encoding,
            bridge.sample_encoding_support.as_ref(),
        )?;
        let audio_b64 = BASE64.encode(wire_audio.bytes.as_ref());
        let request = serde_json::to_string(&ClassifierRequest::new(
            request_id,
            wire_audio.encoding,
            &audio_b64,
            sample_rate_hz,
            options,
        ))
        .map_err(|error| format!("failed to serialize classifier request: {error}"))?;
        let response_line = bridge
            .exchange_line_within(&request, request_timeout)
            .await?;
        Self::parse_response(request_id, requested_protocol_version, &response_line)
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
            // Backstop for any path that drops a bridge without retiring it.
            // Its SIGKILL skips BirdNET's shared-memory cleanup, so a live
            // bridge should end via `shutdown()` / `retire_after_failure()`.
            .kill_on_drop(true)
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
            sample_encoding_support: None,
            timed_out: false,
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
        bridge.close_and_wait().await;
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
        let request = serde_json::to_value(ClassifierRequest::new(
            42,
            PcmSampleEncoding::Pcm16Le,
            &encoded_pcm,
            16_000,
            None,
        ))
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
        let request = serde_json::to_value(ClassifierRequest::new(
            1,
            PcmSampleEncoding::Pcm16Le,
            "",
            48_000,
            Some(&options),
        ))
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

    #[cfg(unix)]
    #[tokio::test]
    async fn a_hung_helper_is_killed_and_reaped_on_timeout() {
        const TEST_REQUEST_TIMEOUT: Duration = Duration::from_secs(1);
        let tmp = tempfile::tempdir().unwrap();
        let pid_path = tmp.path().join("helper.pid");
        // `exec` keeps the pid: the hung helper is the process written out.
        let script = format!("echo $$ > '{}'; exec sleep 600", pid_path.display());
        let command_json = serde_json::to_string(&["sh", "-c", script.as_str()]).unwrap();
        let mut annotator = ManifestClassificationAnnotator::from_command_json(Some(&command_json))
            .unwrap()
            .unwrap();
        annotator.request_timeout = TEST_REQUEST_TIMEOUT;

        let error = annotator
            .classify_render_with_options(&[0, 0], PcmSampleEncoding::Pcm16Le, 16_000, None)
            .await
            .expect_err("a helper that never answers times out");
        assert!(error.contains("timed out"), "{error}");
        assert!(annotator.bridge.is_none());

        let pid = std::fs::read_to_string(&pid_path).unwrap();
        let still_alive = std::process::Command::new("kill")
            .args(["-0", pid.trim()])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success();
        assert!(!still_alive, "hung helper {pid} must not outlive its timeout");
    }
}
