//! Wire sample encodings of the sidecar's server-side audio (use-case plan 4E):
//! the classifier render (`classifier_render.sample_format`, the helper
//! request, `raw_render_bytes`) and `raw_audio_frame` manifests.
//!
//! With `classifier_render_f32le_enabled` off the render stays the legacy
//! `pcm16le` bytes (scale 32767, round) bit for bit; on, it is `f32le` and
//! the float render reaches BirdNET/YAMNet without a 16-bit re-quantisation.
//! With `raw_audio_frame_pcm24le_enabled` on, raw frames go out as packed
//! `pcm24le` so 24-bit node audio (wire mode 2) survives to Python ingest.
//! Codec: `minimappr_core::pcm_sample_codec`.

use minimappr_core::pcm_sample_codec::{
    decode_pcm_samples, encode_interleaved_channels, encode_pcm_samples, PcmQuantization,
    PcmSampleCodecError, PcmSampleEncoding,
};

/// Legacy 16-bit scale of the render and raw-frame encoders. Kept so the
/// flag-off wire stays byte-identical to before 4E.
const LEGACY_PCM16_SCALE: f32 = 32_767.0;

pub fn classifier_render_sample_encoding(f32le_enabled: bool) -> PcmSampleEncoding {
    if f32le_enabled {
        PcmSampleEncoding::F32Le
    } else {
        PcmSampleEncoding::Pcm16Le
    }
}

#[allow(dead_code)] // called once the integrator wires dsp_manifest_buffering.rs
pub fn raw_audio_frame_sample_encoding(pcm24le_enabled: bool) -> PcmSampleEncoding {
    if pcm24le_enabled {
        PcmSampleEncoding::Pcm24Le
    } else {
        PcmSampleEncoding::Pcm16Le
    }
}

/// The pre-4E classifier render / raw frame 16-bit encoder.
pub fn legacy_pcm16le(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        let level = (sample.clamp(-1.0, 1.0) * LEGACY_PCM16_SCALE).round() as i16;
        bytes.extend_from_slice(&level.to_le_bytes());
    }
    bytes
}

/// Mono classifier render samples → wire bytes in `encoding`.
pub fn encode_classifier_render_samples(samples: &[f32], encoding: PcmSampleEncoding) -> Vec<u8> {
    match encoding {
        PcmSampleEncoding::Pcm16Le => legacy_pcm16le(samples),
        other => encode_pcm_samples(samples, other, PcmQuantization::Round),
    }
}

/// Render bytes as the legacy `pcm16le` a helper without `f32le` support
/// reads: exactly what the render would have been with the flag off.
pub fn classifier_render_as_legacy_pcm16le(
    render_bytes: &[u8],
    encoding: PcmSampleEncoding,
) -> Result<Vec<u8>, PcmSampleCodecError> {
    match encoding {
        PcmSampleEncoding::Pcm16Le => Ok(render_bytes.to_vec()),
        other => Ok(legacy_pcm16le(&decode_pcm_samples(render_bytes, other)?)),
    }
}

/// Channel-first raw frame → interleaved wire bytes. Raw frames come from
/// integer node audio no wider than 24 bits, so rounding loses nothing.
pub fn encode_raw_audio_frame(
    channels: &[Vec<f32>],
    encoding: PcmSampleEncoding,
) -> Option<Vec<u8>> {
    match encoding {
        PcmSampleEncoding::Pcm16Le => {
            let frame_count = channels.iter().map(Vec::len).min().unwrap_or(0);
            if channels.is_empty() || frame_count == 0 {
                return None;
            }
            let interleaved: Vec<f32> = (0..frame_count)
                .flat_map(|frame_index| channels.iter().map(move |channel| channel[frame_index]))
                .collect();
            Some(legacy_pcm16le(&interleaved))
        }
        other => encode_interleaved_channels(channels, other, PcmQuantization::Round),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_off_render_is_the_legacy_pcm16_bytes() {
        let samples = [0.0_f32, 0.5, -0.5, 1.2, -1.2, 1.0e-5];
        let bytes =
            encode_classifier_render_samples(&samples, classifier_render_sample_encoding(false));
        let levels: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(levels, vec![0, 16_384, -16_384, 32_767, -32_767, 0]);
    }

    #[test]
    fn flag_on_render_is_lossless_f32le() {
        let samples = [0.0_f32, 1.0e-6, -0.333_333, 0.75];
        let encoding = classifier_render_sample_encoding(true);
        let bytes = encode_classifier_render_samples(&samples, encoding);
        assert_eq!(bytes.len(), samples.len() * 4);
        assert_eq!(
            decode_pcm_samples(&bytes, encoding).unwrap(),
            samples.to_vec()
        );
    }

    #[test]
    fn legacy_helper_conversion_matches_a_flag_off_render() {
        let samples: Vec<f32> = (0..64)
            .map(|index| (index as f32 * 0.37).sin() * 0.3)
            .collect();
        let f32_render = encode_classifier_render_samples(&samples, PcmSampleEncoding::F32Le);
        assert_eq!(
            classifier_render_as_legacy_pcm16le(&f32_render, PcmSampleEncoding::F32Le).unwrap(),
            legacy_pcm16le(&samples)
        );
        assert!(classifier_render_as_legacy_pcm16le(&[0, 0, 0], PcmSampleEncoding::F32Le).is_err());
    }

    #[test]
    fn raw_frame_pcm16_matches_the_legacy_interleaver_and_pcm24_keeps_24_bits() {
        let channels = vec![vec![0.5_f32, 0.25], vec![-0.5, 3.0 / 8_388_608.0]];
        let legacy =
            encode_raw_audio_frame(&channels, raw_audio_frame_sample_encoding(false)).unwrap();
        assert_eq!(
            legacy,
            legacy_pcm16le(&[0.5, -0.5, 0.25, 3.0 / 8_388_608.0])
        );
        let wide =
            encode_raw_audio_frame(&channels, raw_audio_frame_sample_encoding(true)).unwrap();
        assert_eq!(wide.len(), 4 * 3);
        assert_eq!(
            decode_pcm_samples(&wide, PcmSampleEncoding::Pcm24Le).unwrap(),
            vec![0.5, -0.5, 0.25, 3.0 / 8_388_608.0]
        );
        assert!(encode_raw_audio_frame(&[], PcmSampleEncoding::Pcm24Le).is_none());
    }
}
