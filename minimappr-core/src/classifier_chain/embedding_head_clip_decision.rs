//! Clip-level decision of an embedding head (a small classifier on YAMNet
//! embeddings, such as the drone head) from its per-frame softmax rows. An
//! exact port of the post-inference decision in the reference Python
//! implementation in the MinimapPR repository.
//!
//! A positive class qualifies only when the fraction of frames it *wins*
//! (argmax over all classes, negative included) while reaching
//! `min_confidence` is non-zero and meets `min_frame_fraction`; the argmax
//! condition stops an ambient-dominant clip from relabelling (a live clip
//! scored ambient 0.969 and drone 0.835 on different frames). Optional
//! gates: clip mean must beat the negative class's mean by `ambient_margin`,
//! and the winner's clip mean must clear `min_mean_confidence`. Winner =
//! qualified class with the highest clip mean (lowest index on ties).
//!
//! Short-clip rule: the class must also win
//! `min_winning_frame_count` frames, capped at the clip's frame count. A 2 s
//! clip has 4 YAMNet frames, where the 0.2 fraction alone lets one frame label.
//!
//! Precision follows numpy: probabilities, clip means and the per-frame
//! threshold comparison are f32; fractions and the gates are f64.

use super::classifier_chain_error::ClassifierChainError;

/// Label reported when no positive class qualifies.
pub const EMBEDDING_HEAD_UNKNOWN_LABEL: &str = "unknown";
/// Negative-class names tried, in order, when metadata names none.
pub const NEGATIVE_LABEL_CANDIDATES: [&str; 2] = ["ambient", "no_drone"];

/// `DroneHeadClassifier` constructor gates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbeddingHeadClipDecisionConfig {
    /// Per-frame probability a winning frame must reach.
    pub min_confidence: f64,
    /// Fraction of frames a class must win (clamped to [0, 1]).
    pub min_frame_fraction: f64,
    /// 0 = off. Clamped to [0, 1].
    pub ambient_margin: f64,
    /// 0 = off. Clamped to [0, 1].
    pub min_mean_confidence: f64,
    /// Frames a class must win, capped at the frame count (1 = fraction only).
    pub min_winning_frame_count: u32,
}

impl Default for EmbeddingHeadClipDecisionConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.5,
            min_frame_fraction: 0.2,
            ambient_margin: 0.0,
            min_mean_confidence: 0.0,
            min_winning_frame_count: 1,
        }
    }
}

/// The head's output labels with the negative class resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingHeadLabelSet {
    pub labels: Vec<String>,
    pub negative_index: usize,
    pub positive_indices: Vec<usize>,
}

impl EmbeddingHeadLabelSet {
    /// `negative_label` is the model metadata's `negative_label`. Explicit
    /// wins when present in `labels`; else the first known candidate; else
    /// `labels[0]`.
    pub fn resolve(labels: Vec<String>, negative_label: Option<&str>) -> Result<Self, ClassifierChainError> {
        if labels.len() < 2 {
            return Err(ClassifierChainError::InvalidEmbeddingHeadLabels {
                detail: format!("an embedding head needs at least 2 labels, got {}", labels.len()),
            });
        }
        let lowered: Vec<String> = labels.iter().map(|label| label.trim().to_lowercase()).collect();
        let explicit_negative = negative_label
            .map(|label| label.trim().to_lowercase())
            .filter(|label| !label.is_empty() && lowered.contains(label));
        let negative = explicit_negative.unwrap_or_else(|| {
            NEGATIVE_LABEL_CANDIDATES
                .iter()
                .find(|candidate| lowered.iter().any(|label| label == *candidate))
                .map(|candidate| candidate.to_string())
                .unwrap_or_else(|| lowered[0].clone())
        });
        let negative_index = lowered.iter().position(|label| *label == negative).expect("negative is in labels");
        let positive_indices = (0..lowered.len()).filter(|index| lowered[*index] != negative).collect();
        Ok(Self { labels, negative_index, positive_indices })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingHeadClipDecision {
    /// None when the clip is labelled unknown.
    pub winner_label_index: Option<usize>,
    pub label: String,
    /// Winner's clip-mean probability, 0 when unknown.
    pub confidence: f64,
    /// Per label index (reported as `scores` on the server).
    pub clip_max: Vec<f32>,
    pub clip_mean: Vec<f32>,
    /// Per label index; None for the negative class.
    pub frame_fractions: Vec<Option<f64>>,
    pub frame_count: usize,
}

/// `frame_probabilities` is row-major `[frame_count, labels.len()]`.
pub fn embedding_head_clip_decision(
    frame_probabilities: &[f32],
    labels: &EmbeddingHeadLabelSet,
    config: &EmbeddingHeadClipDecisionConfig,
) -> Result<EmbeddingHeadClipDecision, ClassifierChainError> {
    let label_count = labels.labels.len();
    if frame_probabilities.is_empty() || !frame_probabilities.len().is_multiple_of(label_count) {
        return Err(ClassifierChainError::InvalidFrameProbabilities {
            detail: format!(
                "{} values is not a non-empty whole number of {label_count}-label frames",
                frame_probabilities.len()
            ),
        });
    }
    let frame_count = frame_probabilities.len() / label_count;
    let frames: Vec<&[f32]> = frame_probabilities.chunks_exact(label_count).collect();
    let min_frame_fraction = config.min_frame_fraction.clamp(0.0, 1.0);
    let ambient_margin = config.ambient_margin.clamp(0.0, 1.0);
    let min_mean_confidence = config.min_mean_confidence.clamp(0.0, 1.0);
    // numpy compares a float32 array against a Python float in float32.
    let per_frame_threshold = config.min_confidence as f32;

    let mut clip_max = vec![f32::NEG_INFINITY; label_count];
    let mut clip_sum = vec![0.0_f32; label_count];
    for frame in &frames {
        for (index, probability) in frame.iter().enumerate() {
            clip_max[index] = clip_max[index].max(*probability);
            clip_sum[index] += *probability;
        }
    }
    let clip_mean: Vec<f32> = clip_sum.iter().map(|sum| sum / frame_count as f32).collect();
    let frame_argmax: Vec<usize> = frames.iter().map(|frame| first_argmax(frame)).collect();

    let mut frame_fractions = vec![None; label_count];
    let mut winning_frame_counts = vec![0_usize; label_count];
    for &index in &labels.positive_indices {
        let winning_frames = frames
            .iter()
            .zip(&frame_argmax)
            .filter(|(frame, argmax)| **argmax == index && frame[index] >= per_frame_threshold)
            .count();
        winning_frame_counts[index] = winning_frames;
        frame_fractions[index] = Some(winning_frames as f64 / frame_count as f64);
    }
    let required_winning_frames = (config.min_winning_frame_count.max(1) as usize).min(frame_count);

    let negative_mean = f64::from(clip_mean[labels.negative_index]);
    let qualifies = |index: usize| {
        let fraction = frame_fractions[index].expect("positive classes carry a fraction");
        fraction > 0.0
            && fraction >= min_frame_fraction
            && winning_frame_counts[index] >= required_winning_frames
            && (ambient_margin <= 0.0 || f64::from(clip_mean[index]) >= negative_mean + ambient_margin)
    };
    // Highest clip mean wins; a strict comparison keeps the lowest index on ties.
    let mut winner: Option<usize> = None;
    for &index in labels.positive_indices.iter().filter(|index| qualifies(**index)) {
        if winner.is_none_or(|best| clip_mean[index] > clip_mean[best]) {
            winner = Some(index);
        }
    }
    let winner = winner.filter(|index| f64::from(clip_mean[*index]) >= min_mean_confidence);
    let (label, confidence) = match winner {
        Some(index) => (labels.labels[index].clone(), f64::from(clip_mean[index])),
        None => (EMBEDDING_HEAD_UNKNOWN_LABEL.to_string(), 0.0),
    };
    Ok(EmbeddingHeadClipDecision {
        winner_label_index: winner,
        label,
        confidence,
        clip_max,
        clip_mean,
        frame_fractions,
        frame_count,
    })
}

/// numpy `argmax`: the first index of the maximum.
fn first_argmax(values: &[f32]) -> usize {
    let mut best_index = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best_index] {
            best_index = index;
        }
    }
    best_index
}
