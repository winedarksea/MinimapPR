//! Store-forward per-frame sample count, derived from the PCM body itself.
//!
//! The JSON `samples_per_channel` / `end - start` fields are client claims;
//! the ingest path sizes allocations from the envelope's sample count, so the
//! count must come from (and agree with) the audio actually carried.

/// Store-forward audio is always PCM16LE (`minimappr_core::audio_payload`).
const STORE_FORWARD_PCM16_BYTES_PER_SAMPLE: u64 = 2;
const BASE64_CHARS_PER_QUANTUM: usize = 4;
const BASE64_BYTES_PER_QUANTUM: usize = 3;
const BASE64_PAD: u8 = b'=';

/// Exact decoded length of padded standard base64, without decoding it.
/// Character validity is checked later by the DSP worker's real decode.
fn padded_base64_decoded_len(encoded: &str) -> Result<u64, String> {
    let bytes = encoded.as_bytes();
    if !bytes.len().is_multiple_of(BASE64_CHARS_PER_QUANTUM) {
        return Err("store-forward samples_b64 is not padded base64".to_string());
    }
    let padding = bytes
        .iter()
        .rev()
        .take(BASE64_CHARS_PER_QUANTUM - 2)
        .take_while(|byte| **byte == BASE64_PAD)
        .count();
    let decoded_len = bytes.len() / BASE64_CHARS_PER_QUANTUM * BASE64_BYTES_PER_QUANTUM;
    Ok((decoded_len - padding) as u64)
}

/// Per-channel sample count of one store-forward frame. `Ok(None)` when the
/// frame carries no PCM (nothing to verify a claim against); `Err` when the
/// declared count or sample indices disagree with the PCM.
pub(crate) fn store_forward_frame_sample_count(
    samples_b64: Option<&str>,
    channels: u16,
    declared_samples_per_channel: Option<u32>,
    start_sample_index: Option<u64>,
    end_sample_index: Option<u64>,
) -> Result<Option<u64>, String> {
    let Some(samples_b64) = samples_b64 else {
        return Ok(None);
    };
    if channels == 0 {
        return Err("store-forward frame must have at least one channel".to_string());
    }
    let pcm_bytes = padded_base64_decoded_len(samples_b64)?;
    let bytes_per_frame = STORE_FORWARD_PCM16_BYTES_PER_SAMPLE * u64::from(channels);
    if !pcm_bytes.is_multiple_of(bytes_per_frame) {
        return Err("store-forward PCM byte count is not whole samples per channel".to_string());
    }
    let pcm_samples_per_channel = pcm_bytes / bytes_per_frame;
    if declared_samples_per_channel
        .is_some_and(|declared| u64::from(declared) != pcm_samples_per_channel)
    {
        return Err("store-forward samples_per_channel does not match PCM payload".to_string());
    }
    if let (Some(start), Some(end)) = (start_sample_index, end_sample_index) {
        if end.checked_sub(start) != Some(pcm_samples_per_channel) {
            return Err("store-forward frame sample indices do not match PCM payload".to_string());
        }
    }
    Ok(Some(pcm_samples_per_channel))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 8 zero bytes: 4 mono PCM16 samples.
    const FOUR_MONO_SAMPLES_B64: &str = "AAAAAAAAAAA=";

    #[test]
    fn count_comes_from_the_pcm_body() {
        assert_eq!(
            store_forward_frame_sample_count(
                Some(FOUR_MONO_SAMPLES_B64),
                1,
                Some(4),
                Some(10),
                Some(14)
            ),
            Ok(Some(4))
        );
        assert_eq!(
            store_forward_frame_sample_count(Some(FOUR_MONO_SAMPLES_B64), 2, None, None, None),
            Ok(Some(2))
        );
    }

    #[test]
    fn inflated_claims_are_rejected() {
        assert!(store_forward_frame_sample_count(
            Some(FOUR_MONO_SAMPLES_B64),
            1,
            Some(u32::MAX),
            None,
            None
        )
        .is_err());
        assert!(store_forward_frame_sample_count(
            Some(FOUR_MONO_SAMPLES_B64),
            1,
            None,
            Some(0),
            Some(u64::MAX)
        )
        .is_err());
        assert!(store_forward_frame_sample_count(
            Some(FOUR_MONO_SAMPLES_B64),
            1,
            None,
            Some(5),
            Some(1)
        )
        .is_err());
    }

    #[test]
    fn malformed_pcm_is_rejected_and_absent_pcm_is_unverified() {
        assert!(store_forward_frame_sample_count(Some("AAA"), 1, None, None, None).is_err());
        assert!(store_forward_frame_sample_count(Some("AAAA"), 1, None, None, None).is_err());
        assert!(
            store_forward_frame_sample_count(Some(FOUR_MONO_SAMPLES_B64), 0, None, None, None)
                .is_err()
        );
        assert_eq!(
            store_forward_frame_sample_count(None, 1, Some(4), None, None),
            Ok(None)
        );
    }
}
