//! NumPy `.npy` (format 1.0) encoding of channels-first float32 audio, so
//! stems load losslessly with plain `numpy.load` (no audio library needed).

const NPY_MAGIC: &[u8] = b"\x93NUMPY";
const NPY_FORMAT_VERSION: [u8; 2] = [1, 0];
/// Header (magic + version + length + dict) is padded to this alignment.
const NPY_HEADER_ALIGNMENT: usize = 64;
const NPY_PREAMBLE_BYTES: usize = NPY_MAGIC.len() + NPY_FORMAT_VERSION.len() + 2;
const FLOAT32_BYTES: usize = 4;

/// Encode `channels` (each one channel's samples) as a C-order little-endian
/// float32 array of shape `(channel_count, frame_count)`. Shorter channels
/// are zero-padded to the longest.
pub fn encode_float32_channels_first_npy(channels: &[Vec<f32>]) -> Result<Vec<u8>, String> {
    let frames = channels.iter().map(Vec::len).max().unwrap_or(0);
    let dictionary = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}",
        channels.len(),
        frames
    );
    let unpadded = NPY_PREAMBLE_BYTES + dictionary.len() + 1;
    let total_header = unpadded.div_ceil(NPY_HEADER_ALIGNMENT) * NPY_HEADER_ALIGNMENT;
    let header_length = u16::try_from(total_header - NPY_PREAMBLE_BYTES)
        .map_err(|_| format!("npy header too long for shape {dictionary}"))?;
    let mut out = Vec::with_capacity(total_header + channels.len() * frames * FLOAT32_BYTES);
    out.extend_from_slice(NPY_MAGIC);
    out.extend_from_slice(&NPY_FORMAT_VERSION);
    out.extend_from_slice(&header_length.to_le_bytes());
    out.extend_from_slice(dictionary.as_bytes());
    out.extend(std::iter::repeat_n(b' ', total_header - unpadded));
    out.push(b'\n');
    for channel in channels {
        for frame in 0..frames {
            let value = channel.get(frame).copied().unwrap_or(0.0);
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_is_aligned_and_data_is_channels_first() {
        let bytes = encode_float32_channels_first_npy(&[vec![1.0, 2.0], vec![3.0]]).unwrap();
        let header_length = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let data_start = NPY_PREAMBLE_BYTES + header_length;
        assert_eq!(data_start % NPY_HEADER_ALIGNMENT, 0);
        assert_eq!(bytes[data_start - 1], b'\n');
        let header = std::str::from_utf8(&bytes[NPY_PREAMBLE_BYTES..data_start]).unwrap();
        assert!(header.contains("'shape': (2, 2)"));
        let values: Vec<f32> = bytes[data_start..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(values, vec![1.0, 2.0, 3.0, 0.0]);
    }
}
