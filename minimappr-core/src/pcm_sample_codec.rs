//! Server-side PCM sample codec: `f32le`, `pcm16le` and packed `pcm24le`
//! (use-case plan 4E: the server stops re-quantising audio).
//!
//! Python twin `minimappr/utils/pcm_sample_codec.py`; both read
//! `tests/fixtures/pcm_sample_codec_cases.json` and must produce identical
//! bytes.
//!
//! Contract:
//! - Integer full scale is `2^(bits-1)`: encode `floor(x * 2^(bits-1) + d + 0.5)`
//!   clamped to `[-2^(bits-1), 2^(bits-1) - 1]`, decode `int / 2^(bits-1)`.
//!   This matches the firmware wire decode (`int / 2^(bits-1)`), so a
//!   decode → encode round trip at the same width is lossless.
//! - `d` is 0 for [`PcmQuantization::Round`] and a TPDF dither of ±1 LSB peak
//!   for [`PcmQuantization::TpdfDither`]. The dither is counter based (a hash
//!   of `seed + 2·index` and `seed + 2·index + 1`), so it vectorises in numpy
//!   and a caller writing frame by frame passes the running sample index
//!   instead of restarting the sequence (a restarted sequence repeats every
//!   frame and is audible as a buzz).
//! - Arithmetic is f64; `floor(v + 0.5)` (not round-half-even) so both
//!   languages tie-break identically. Non-finite input encodes as 0.

/// Wire sample encodings the server reads and writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PcmSampleEncoding {
    /// IEEE-754 binary32 little endian: no re-quantisation.
    F32Le,
    /// Signed 16-bit little endian.
    #[default]
    Pcm16Le,
    /// Signed 24-bit little endian, packed (3 bytes per sample).
    Pcm24Le,
}

impl PcmSampleEncoding {
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::F32Le => "f32le",
            Self::Pcm16Le => "pcm16le",
            Self::Pcm24Le => "pcm24le",
        }
    }

    pub fn from_wire_name(name: &str) -> Result<Self, PcmSampleCodecError> {
        match name {
            "f32le" => Ok(Self::F32Le),
            "pcm16le" => Ok(Self::Pcm16Le),
            "pcm24le" => Ok(Self::Pcm24Le),
            other => Err(PcmSampleCodecError::UnknownEncoding(other.to_string())),
        }
    }

    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32Le => 4,
            Self::Pcm16Le => 2,
            Self::Pcm24Le => 3,
        }
    }

    const fn integer_bits(self) -> Option<u32> {
        match self {
            Self::F32Le => None,
            Self::Pcm16Le => Some(16),
            Self::Pcm24Le => Some(24),
        }
    }
}

/// How a float sample becomes an integer (ignored for `f32le`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PcmQuantization {
    /// Round to nearest; right for data that came from an integer source of at
    /// most the target width (no information to protect below one LSB).
    #[default]
    Round,
    /// Round after adding ±1 LSB triangular dither: listening output, so
    /// quiet tails fade into noise instead of truncation distortion.
    TpdfDither {
        seed: u32,
        /// Index of the first sample in this call within the whole stream.
        first_sample_index: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PcmSampleCodecError {
    UnknownEncoding(String),
    MisalignedLength {
        encoding: PcmSampleEncoding,
        byte_length: usize,
    },
}

impl std::fmt::Display for PcmSampleCodecError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownEncoding(name) => {
                write!(formatter, "unknown PCM sample encoding {name:?}")
            }
            Self::MisalignedLength {
                encoding,
                byte_length,
            } => write!(
                formatter,
                "{} payload of {byte_length} bytes is not a whole number of samples",
                encoding.wire_name()
            ),
        }
    }
}

impl std::error::Error for PcmSampleCodecError {}

/// Chris Wellons' `lowbias32` integer hash: cheap, well mixed, and exact in
/// numpy uint64 arithmetic (masked to 32 bits).
const fn lowbias32(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    value
}

const TWO_POW_32: f64 = 4_294_967_296.0;

/// TPDF dither in LSB for one sample: difference of two uniform u32 draws
/// scaled by 2^-32, triangular on (-1, 1).
pub fn tpdf_dither_lsb(seed: u32, sample_index: u64) -> f64 {
    let key = seed.wrapping_add((sample_index as u32).wrapping_mul(2));
    let first_draw = lowbias32(key);
    let second_draw = lowbias32(key.wrapping_add(1));
    (first_draw as f64 - second_draw as f64) / TWO_POW_32
}

fn quantise_sample(sample: f32, bits: u32, dither_lsb: f64) -> i32 {
    if !sample.is_finite() {
        return 0;
    }
    let full_scale = (1_i64 << (bits - 1)) as f64;
    let level = (sample as f64 * full_scale + dither_lsb + 0.5).floor();
    level.clamp(-full_scale, full_scale - 1.0) as i32
}

fn quantised_samples(
    samples: &[f32],
    bits: u32,
    quantization: PcmQuantization,
) -> impl Iterator<Item = i32> + '_ {
    samples.iter().enumerate().map(move |(offset, sample)| {
        let dither_lsb = match quantization {
            PcmQuantization::Round => 0.0,
            PcmQuantization::TpdfDither {
                seed,
                first_sample_index,
            } => tpdf_dither_lsb(seed, first_sample_index.wrapping_add(offset as u64)),
        };
        quantise_sample(*sample, bits, dither_lsb)
    })
}

/// Encodes (already interleaved) float samples. `quantization` is ignored for
/// `f32le`.
pub fn encode_pcm_samples(
    samples: &[f32],
    encoding: PcmSampleEncoding,
    quantization: PcmQuantization,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * encoding.bytes_per_sample());
    match encoding.integer_bits() {
        None => {
            for sample in samples {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
        Some(16) => {
            for level in quantised_samples(samples, 16, quantization) {
                bytes.extend_from_slice(&(level as i16).to_le_bytes());
            }
        }
        Some(bits) => {
            for level in quantised_samples(samples, bits, quantization) {
                bytes.extend_from_slice(&level.to_le_bytes()[..3]);
            }
        }
    }
    bytes
}

/// Decodes to float samples (`int / 2^(bits-1)` for integer encodings).
pub fn decode_pcm_samples(
    bytes: &[u8],
    encoding: PcmSampleEncoding,
) -> Result<Vec<f32>, PcmSampleCodecError> {
    let width = encoding.bytes_per_sample();
    if !bytes.len().is_multiple_of(width) {
        return Err(PcmSampleCodecError::MisalignedLength {
            encoding,
            byte_length: bytes.len(),
        });
    }
    let chunks = bytes.chunks_exact(width);
    Ok(match encoding {
        PcmSampleEncoding::F32Le => chunks
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect(),
        PcmSampleEncoding::Pcm16Le => chunks
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32_768.0)
            .collect(),
        PcmSampleEncoding::Pcm24Le => chunks
            .map(|chunk| {
                // Sign-extend by placing the 24 bits in the top of an i32.
                let level = i32::from_le_bytes([0, chunk[0], chunk[1], chunk[2]]) >> 8;
                (level as f64 / 8_388_608.0) as f32
            })
            .collect(),
    })
}

/// Interleaves channel-first float samples (frame-major), truncating to the
/// shortest channel, then encodes. `None` when there is nothing to encode.
pub fn encode_interleaved_channels(
    channels: &[Vec<f32>],
    encoding: PcmSampleEncoding,
    quantization: PcmQuantization,
) -> Option<Vec<u8>> {
    let frame_count = channels.iter().map(Vec::len).min().unwrap_or(0);
    if channels.is_empty() || frame_count == 0 {
        return None;
    }
    let mut interleaved = Vec::with_capacity(frame_count * channels.len());
    for frame_index in 0..frame_count {
        for channel in channels {
            interleaved.push(channel[frame_index]);
        }
    }
    Some(encode_pcm_samples(&interleaved, encoding, quantization))
}

#[cfg(test)]
#[path = "pcm_sample_codec_tests.rs"]
mod tests;
