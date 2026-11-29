use minimappr_core::pcm_sample_codec::PcmSampleEncoding;
use tracing::warn;

use std::sync::Arc;

use crate::{
    classifier_helper::ManifestClassificationAnnotator,
    diagnostics::IngestDiagnostics,
    dsp_detection_funnel_counters::{record_detection_funnel, ClassificationDropReason},
    dsp_events::DspEventPublisher,
    dsp_worker::{ClassificationRequest, SharedDspState},
    manifests::DspManifest,
};

#[path = "classification_priority_queue.rs"]
mod classification_priority_queue;
use classification_priority_queue::{
    classification_request_clip_kind, ClassificationPriorityQueue,
};

/// Dedicated actor that owns the BirdNET subprocess bridge and processes
/// `ClassificationRequest`s from a flume bounded channel, decoupling BirdNET
/// latency from the main DSP pipeline.
///
/// PCM bytes arrive in-memory via the channel and are forwarded to the helper
/// over stdin as inline base64 payloads. The annotated manifest is published
/// through the shared SSE/replay publisher — no ManifestStore or temp PCM file write.
///
/// Event classifier clips are served before the scheduled survey render
/// (`classification_priority_queue`), so a survey backlog never starves them.
pub struct ClassificationWorker {
    pub annotator: ManifestClassificationAnnotator,
    pub rx: flume::Receiver<ClassificationRequest>,
    /// Shared publisher to SSE consumers. When Some, annotated manifests are
    /// replayable and streamed after BirdNET runs. When None, manifests are discarded.
    pub dsp_event_publisher: Option<DspEventPublisher>,
    /// A shed backlog request counts in `total_classification_drops`, like a
    /// full channel at `try_send` did before the priority queue drained it.
    pub state: SharedDspState,
    /// Detection funnel (`backlog_shed`); `None` only in bare tests.
    pub diagnostics: Option<Arc<IngestDiagnostics>>,
}

impl ClassificationWorker {
    pub async fn run_loop(mut self) {
        let mut queue = ClassificationPriorityQueue::default();
        loop {
            if queue.is_empty() {
                match self.rx.recv_async().await {
                    Ok(request) => queue.push(request),
                    Err(_) => break,
                }
            }
            if queue.prioritising_event_clips() {
                while let Ok(request) = self.rx.try_recv() {
                    queue.push(request);
                }
                let max_backlog_per_kind = self.rx.capacity().unwrap_or(usize::MAX);
                for shed in queue.shed_backlog_beyond(max_backlog_per_kind) {
                    record_detection_funnel(self.diagnostics.as_ref(), |funnel| {
                        funnel.record_classification_drop(ClassificationDropReason::BacklogShed)
                    });
                    let drops = {
                        let mut st = self.state.write().await;
                        st.total_classification_drops += 1;
                        st.total_classification_drops
                    };
                    warn!(
                        clip_kind = classification_request_clip_kind(&shed).as_str(),
                        drops,
                        "ClassificationWorker backlog full; publishing the oldest render without labels"
                    );
                    self.publish(unlabelled_manifest(shed)).await;
                }
            }
            let Some(request) = queue.pop_next() else {
                continue;
            };
            let manifest = self.classify(request).await;
            self.publish(manifest).await;
        }
        self.annotator.shutdown().await;
    }

    async fn classify(&mut self, request: ClassificationRequest) -> DspManifest {
        let mut manifest = request.pending_manifest;
        manifest.raw_render_bytes = request.raw_render_bytes.clone();
        let classification = match render_sample_encoding(&manifest) {
            Ok(render_encoding) => {
                self.annotator
                    .classify_render_with_options(
                        &request.pcm_bytes,
                        render_encoding,
                        request.sample_rate_hz,
                        request.helper_options.as_ref(),
                    )
                    .await
            }
            Err(error) => Err(error),
        };
        match classification {
            Ok(Some(cls)) => {
                if let Some(bn) = manifest.birdnet.as_mut() {
                    bn.label = Some(cls.label);
                    bn.label_confidence = Some(cls.label_confidence);
                    bn.scores = Some(cls.scores);
                    bn.features = cls.features;
                    let segment_rows = cls.helper_output.segment_rows;
                    bn.segment_rows = (!segment_rows.is_empty()).then_some(segment_rows);
                }
            }
            Ok(None) => {}
            Err(err) => {
                warn!(error = %err, "ClassificationWorker: BirdNET annotation failed");
            }
        }
        manifest
    }

    async fn publish(&self, manifest: DspManifest) {
        if let Some(ref publisher) = self.dsp_event_publisher {
            let _ = publisher.publish(manifest).await;
        }
    }
}

/// Encoding of the render bytes (`classifier_render.sample_format`, plan 4E).
/// Every render manifest carries the payload; a request without one predates
/// 4E, when renders were always pcm16le.
fn render_sample_encoding(manifest: &DspManifest) -> Result<PcmSampleEncoding, String> {
    match manifest.classifier_render.as_ref() {
        Some(render) => PcmSampleEncoding::from_wire_name(&render.sample_format)
            .map_err(|error| error.to_string()),
        None => Ok(PcmSampleEncoding::Pcm16Le),
    }
}

fn unlabelled_manifest(request: ClassificationRequest) -> DspManifest {
    let mut manifest = request.pending_manifest;
    manifest.raw_render_bytes = request.raw_render_bytes;
    manifest
}

#[cfg(test)]
#[path = "classification_tests.rs"]
mod classification_tests;
