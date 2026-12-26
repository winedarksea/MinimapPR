//! Percent encoding without a browser, so URL formats can be tested on the host.

/// Same unreserved set as `encodeURIComponent`.
pub fn encode_uri_component_pure(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        let unreserved = byte.is_ascii_alphanumeric()
            || matches!(
                byte,
                b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')'
            );
        if unreserved {
            encoded.push(byte as char);
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

/// Decode one part of a raw `use_location().pathname`. Not from a route parameter:
/// the router has decoded that once more, which turns "p%41q" into "pAq".
pub fn decode_path_part(part: &str) -> Option<String> {
    // `+` is a space only in a query.
    decode_query_component(&part.replace('+', "%2B")).filter(|decoded| !decoded.is_empty())
}

/// Decode one query value; `+` is a space, as browsers write it in forms.
/// `None` for a broken escape or bytes that are not UTF-8.
pub fn decode_query_component(value: &str) -> Option<String> {
    let mut decoded = Vec::with_capacity(value.len());
    let mut bytes = value.bytes();
    while let Some(byte) = bytes.next() {
        decoded.push(match byte {
            b'+' => b' ',
            b'%' => {
                let high = char::from(bytes.next()?).to_digit(16)?;
                let low = char::from(bytes.next()?).to_digit(16)?;
                (high * 16 + low) as u8
            }
            other => other,
        });
    }
    String::from_utf8(decoded).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_part_is_decoded_once() {
        for id in ["barn/north #2 100%", "p%41q", "odd id%2F?#é", "a+b"] {
            assert_eq!(decode_path_part(&encode_uri_component_pure(id)).as_deref(), Some(id));
        }
        for broken in ["", "%zz", "100%", "%FF"] {
            assert_eq!(decode_path_part(broken), None, "{broken}");
        }
    }
}
