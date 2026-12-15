//! Optional sections of the `MMB3` binary audio frame: `0x0040`
//! audio sample format and `0x0080` position fix.
//!
//! - The sample-format section says how many bits each PCM sample carries and
//!   by how many bits the firmware shifted the signal up before quantising.
//!   Decoding `int / 2^(bits-1) / 2^shift` undoes that gain, so absolute level
//!   thresholds downstream stay calibrated whatever gain a node used.
//! - The position-fix section carries a node-reported GNSS position (WGS-84
//!   degrees, altitude above mean sea level in metres) with its fix quality,
//!   HDOP / horizontal accuracy, and the heading the firmware already rotated
//!   its microphone offsets by.
//!
//! A frame without either section is the original wire format: 16-bit PCM, no
//! gain shift, no reported position. Decoding mirrors the reference Python
//! server in the MinimapPR repository byte for byte; both are checked against
//! shared vectors produced by the firmware's own encoder.

use serde::Serialize;

/// Section bit of the 4-byte sample-format section.
pub const AUDIO_SAMPLE_FORMAT_SECTION_BIT: u16 = 0x0040;
/// Section bit of the 36-byte position-fix section (first frame of a batch).
pub const POSITION_FIX_SECTION_BIT: u16 = 0x0080;
pub const AUDIO_SAMPLE_FORMAT_SECTION_BYTES: usize = 4;
pub const POSITION_FIX_SECTION_BYTES: usize = 36;

pub const PCM16_BITS_PER_SAMPLE: u8 = 16;
pub const PCM24_BITS_PER_SAMPLE: u8 = 24;
pub const AUDIO_SAMPLE_FORMAT_TPDF_DITHER_FLAG: u8 = 0x01;

pub const POSITION_FIX_HAS_FIX_FLAG: u16 = 0x01;
pub const POSITION_FIX_HAS_ALTITUDE_FLAG: u16 = 0x02;
pub const POSITION_FIX_HAS_HDOP_FLAG: u16 = 0x04;
pub const POSITION_FIX_HAS_HORIZONTAL_ACCURACY_FLAG: u16 = 0x08;
pub const POSITION_FIX_HAS_SATELLITES_USED_FLAG: u16 = 0x10;
pub const POSITION_FIX_HAS_GGA_FIX_QUALITY_FLAG: u16 = 0x20;
pub const POSITION_FIX_HAS_BAKED_HEADING_FLAG: u16 = 0x40;

/// How a frame's interleaved audio integers are packed and scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct AudioSampleFormat {
    pub bits_per_sample: u8,
    pub gain_shift_bits: u8,
    pub flags: u8,
}

impl AudioSampleFormat {
    /// What a frame without a 0x0040 section carries.
    pub const LEGACY_PCM16: Self = Self {
        bits_per_sample: PCM16_BITS_PER_SAMPLE,
        gain_shift_bits: 0,
        flags: 0,
    };

    pub fn tpdf_dither(&self) -> bool {
        self.flags & AUDIO_SAMPLE_FORMAT_TPDF_DITHER_FLAG != 0
    }

    pub fn bytes_per_sample(&self) -> usize {
        usize::from(self.bits_per_sample / 8)
    }

    /// Audio payload bytes of one frame: samples_per_channel x channels x bits/8.
    pub fn audio_payload_byte_count(&self, samples_per_channel: usize, channels: usize) -> usize {
        samples_per_channel
            .saturating_mul(channels)
            .saturating_mul(self.bytes_per_sample())
    }

    /// Exact power-of-two scale `1 / (2^(bits-1) * 2^shift)`; multiplying by
    /// it equals dividing by both factors bit-for-bit, so the legacy pcm16
    /// path keeps its old `/ 32768.0` output exactly.
    fn sample_scale(&self) -> f32 {
        let exponent = i32::from(self.bits_per_sample) - 1 + i32::from(self.gain_shift_bits);
        2.0_f32.powi(-exponent)
    }

    /// Decodes interleaved little-endian integers (packed 3-byte for 24-bit).
    pub fn decode_interleaved_samples(&self, raw_audio: &[u8]) -> Result<Vec<f32>, String> {
        let bytes_per_sample = self.bytes_per_sample();
        // Public fields allow widths below 8 bits; the remainder below would divide by zero.
        if !matches!(
            self.bits_per_sample,
            PCM16_BITS_PER_SAMPLE | PCM24_BITS_PER_SAMPLE
        ) {
            return Err(format!("unsupported bits_per_sample {}", self.bits_per_sample));
        }
        if !raw_audio.len().is_multiple_of(bytes_per_sample) {
            return Err(format!(
                "audio payload of {} bytes is not a whole number of {}-bit samples",
                raw_audio.len(),
                self.bits_per_sample
            ));
        }
        let scale = self.sample_scale();
        let samples = match self.bits_per_sample {
            PCM16_BITS_PER_SAMPLE => raw_audio
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| f32::from(i16::from_le_bytes(*chunk)) * scale)
                .collect(),
            PCM24_BITS_PER_SAMPLE => raw_audio
                .as_chunks::<3>()
                .0
                .iter()
                .map(|chunk| packed_pcm24le_to_i32(chunk) as f32 * scale)
                .collect(),
            other => return Err(format!("unsupported bits_per_sample {other}")),
        };
        Ok(samples)
    }

    pub fn encode_section(&self) -> [u8; AUDIO_SAMPLE_FORMAT_SECTION_BYTES] {
        [self.bits_per_sample, self.gain_shift_bits, self.flags, 0]
    }
}

/// Sign-extends one packed little-endian 24-bit integer.
fn packed_pcm24le_to_i32(chunk: &[u8; 3]) -> i32 {
    i32::from_le_bytes([0, chunk[0], chunk[1], chunk[2]]) >> 8
}

/// Decodes a 0x0040 section payload. The reserved byte is ignored so a later
/// firmware may use it without breaking this server.
pub fn decode_audio_sample_format_section(payload: &[u8]) -> Result<AudioSampleFormat, String> {
    if payload.len() != AUDIO_SAMPLE_FORMAT_SECTION_BYTES {
        return Err(format!(
            "audio_sample_format section must be {AUDIO_SAMPLE_FORMAT_SECTION_BYTES} bytes, got {}",
            payload.len()
        ));
    }
    let format = AudioSampleFormat {
        bits_per_sample: payload[0],
        gain_shift_bits: payload[1],
        flags: payload[2],
    };
    if !matches!(
        format.bits_per_sample,
        PCM16_BITS_PER_SAMPLE | PCM24_BITS_PER_SAMPLE
    ) {
        return Err(format!(
            "audio_sample_format bits_per_sample must be 16 or 24, got {}",
            format.bits_per_sample
        ));
    }
    // A shift as wide as the sample leaves no signal bits; reject it as corrupt.
    if format.gain_shift_bits >= format.bits_per_sample {
        return Err(format!(
            "audio_sample_format gain_shift_bits {} must be below bits_per_sample {}",
            format.gain_shift_bits, format.bits_per_sample
        ));
    }
    Ok(format)
}

/// Node position / heading the firmware reported. A field whose flag is clear
/// is `None`; a section with `latitude_deg == None` means "GPS present, no
/// fix" (unplaced), while no section at all means no position source.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ReportedPositionFix {
    pub flags: u16,
    pub latitude_deg: Option<f64>,
    pub longitude_deg: Option<f64>,
    pub altitude_msl_m: Option<f32>,
    pub hdop: Option<f32>,
    pub horizontal_accuracy_m: Option<f32>,
    pub satellites_used: Option<u8>,
    pub gga_fix_quality: Option<u8>,
    /// Heading theta the firmware already rotated its sensor offsets by
    /// (x' = x cos - y sin, y' = x sin + y cos).
    pub baked_heading_deg: Option<f32>,
}

impl ReportedPositionFix {
    pub fn has_fix(&self) -> bool {
        self.flags & POSITION_FIX_HAS_FIX_FLAG != 0
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("ReportedPositionFix serializes")
    }

    pub fn encode_section(&self) -> [u8; POSITION_FIX_SECTION_BYTES] {
        let mut section = [0_u8; POSITION_FIX_SECTION_BYTES];
        section[0..2].copy_from_slice(&self.flags.to_le_bytes());
        let latitude = self.latitude_deg.unwrap_or(0.0);
        let longitude = self.longitude_deg.unwrap_or(0.0);
        section[2..10].copy_from_slice(&latitude.to_le_bytes());
        section[10..18].copy_from_slice(&longitude.to_le_bytes());
        section[18..22].copy_from_slice(&self.altitude_msl_m.unwrap_or(0.0).to_le_bytes());
        section[22..26].copy_from_slice(&self.hdop.unwrap_or(0.0).to_le_bytes());
        section[26..30].copy_from_slice(&self.horizontal_accuracy_m.unwrap_or(0.0).to_le_bytes());
        section[30] = self.satellites_used.unwrap_or(0);
        section[31] = self.gga_fix_quality.unwrap_or(0);
        section[32..36].copy_from_slice(&self.baked_heading_deg.unwrap_or(0.0).to_le_bytes());
        section
    }
}

fn le_f64(payload: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes(payload[offset..offset + 8].try_into().expect("8 bytes"))
}

fn le_f32(payload: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(payload[offset..offset + 4].try_into().expect("4 bytes"))
}

/// Decodes a 0x0080 section payload (36 bytes LE).
pub fn decode_position_fix_section(payload: &[u8]) -> Result<ReportedPositionFix, String> {
    if payload.len() != POSITION_FIX_SECTION_BYTES {
        return Err(format!(
            "position_fix section must be {POSITION_FIX_SECTION_BYTES} bytes, got {}",
            payload.len()
        ));
    }
    let flags = u16::from_le_bytes([payload[0], payload[1]]);
    let flagged = |flag: u16| flags & flag != 0;
    let has_fix = flagged(POSITION_FIX_HAS_FIX_FLAG);
    Ok(ReportedPositionFix {
        flags,
        latitude_deg: has_fix.then(|| le_f64(payload, 2)),
        longitude_deg: has_fix.then(|| le_f64(payload, 10)),
        altitude_msl_m: flagged(POSITION_FIX_HAS_ALTITUDE_FLAG).then(|| le_f32(payload, 18)),
        hdop: flagged(POSITION_FIX_HAS_HDOP_FLAG).then(|| le_f32(payload, 22)),
        horizontal_accuracy_m: flagged(POSITION_FIX_HAS_HORIZONTAL_ACCURACY_FLAG)
            .then(|| le_f32(payload, 26)),
        satellites_used: flagged(POSITION_FIX_HAS_SATELLITES_USED_FLAG).then_some(payload[30]),
        gga_fix_quality: flagged(POSITION_FIX_HAS_GGA_FIX_QUALITY_FLAG).then_some(payload[31]),
        baked_heading_deg: flagged(POSITION_FIX_HAS_BAKED_HEADING_FLAG)
            .then(|| le_f32(payload, 32)),
    })
}

#[cfg(test)]
#[path = "binary_frame_sections_tests.rs"]
mod binary_frame_sections_tests;
