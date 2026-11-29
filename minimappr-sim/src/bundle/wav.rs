//! Interleaved PCM WAV encoding matching what `bundle.py` reads (channel i ==
//! `channel_sensor_ids[i]`): 16-bit `int / 32767` (legacy receiver) or packed
//! 24-bit little-endian `int / 2^23` (plan 4K receiver option; the MMB3 wire
//! decode, so the replay bridge re-sends the very same integer codes).

const RIFF_HEADER_BYTES: usize = 44;
const PCM16_BITS_PER_SAMPLE: u16 = 16;
const PCM24_BITS_PER_SAMPLE: u16 = 24;
const PCM_FORMAT_TAG: u16 = 1;
const FMT_CHUNK_BYTES: u32 = 16;
const PCM16_LEGACY_FULL_SCALE: f32 = 32767.0;

/// Scale `bundle.py` divides the codes of a `bits_per_sample` word by.
fn full_scale_code(bits_per_sample: u16) -> f32 {
    if bits_per_sample == PCM16_BITS_PER_SAMPLE {
        PCM16_LEGACY_FULL_SCALE
    } else {
        (1_u32 << (bits_per_sample - 1)) as f32
    }
}

/// Encode channels-first full-scale f32 audio as a PCM16 WAV.
pub fn encode_pcm16_wav(channels: &[Vec<f32>], sample_rate_hz: u32) -> Result<Vec<u8>, String> {
    encode_pcm_wav(channels, sample_rate_hz, PCM16_BITS_PER_SAMPLE)
}

/// Encode channels-first full-scale f32 audio as a 16- or 24-bit PCM WAV.
/// Channels of unequal length (silent dropouts) are zero-padded to the
/// longest. Errors when the RIFF 32-bit size fields would overflow (long
/// multichannel sessions) instead of silently writing a corrupt header.
pub fn encode_pcm_wav(
    channels: &[Vec<f32>],
    sample_rate_hz: u32,
    bits_per_sample: u16,
) -> Result<Vec<u8>, String> {
    if ![PCM16_BITS_PER_SAMPLE, PCM24_BITS_PER_SAMPLE].contains(&bits_per_sample) {
        return Err(format!("unsupported WAV word size {bits_per_sample} bits"));
    }
    let bytes_per_sample = bits_per_sample / 8;
    let channel_count = u16::try_from(channels.len().max(1))
        .map_err(|_| format!("{} channels exceed the WAV limit", channels.len()))?;
    let frames = channels.iter().map(Vec::len).max().unwrap_or(0);
    let data_bytes = frames * channel_count as usize * bytes_per_sample as usize;
    if data_bytes + RIFF_HEADER_BYTES > u32::MAX as usize {
        return Err(format!(
            "{data_bytes} bytes of PCM exceed the 4 GiB RIFF limit; shorten the scenario"
        ));
    }
    let block_align = channel_count * bytes_per_sample;
    let mut out = Vec::with_capacity(RIFF_HEADER_BYTES + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((RIFF_HEADER_BYTES - 8 + data_bytes) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&FMT_CHUNK_BYTES.to_le_bytes());
    out.extend_from_slice(&PCM_FORMAT_TAG.to_le_bytes());
    out.extend_from_slice(&channel_count.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&(sample_rate_hz * block_align as u32).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    let full_scale = full_scale_code(bits_per_sample);
    let max_code = (1_i32 << (bits_per_sample - 1)) - 1;
    for frame in 0..frames {
        for channel in channels {
            let value = channel.get(frame).copied().unwrap_or(0.0);
            let quantized = ((value.clamp(-1.0, 1.0) * full_scale).round() as i32).min(max_code);
            out.extend_from_slice(&quantized.to_le_bytes()[..bytes_per_sample as usize]);
        }
    }
    Ok(out)
}
