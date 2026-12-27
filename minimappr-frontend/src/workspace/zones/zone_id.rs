//! Which ids a zone may have.

/// Speech settings list ids with commas, and an id is part of an address.
pub fn zone_id_problem(id: &str) -> Option<String> {
    let id = id.trim();
    let is_allowed = |letter: char| letter.is_ascii_alphanumeric() || matches!(letter, '-' | '_' | '.');
    if id.is_empty() || !id.chars().all(is_allowed) || !id.contains(|letter: char| letter.is_ascii_alphanumeric()) {
        return Some("The ID may hold letters A to Z, digits, “-”, “_” and “.” only.".to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_id_that_no_setting_could_name_is_refused() {
        for id in ["", " ", "a,b", "a/b", "..", "yard 1", "héron"] {
            assert!(zone_id_problem(id).is_some(), "{id}");
        }
        assert_eq!(zone_id_problem("zone-1.b_C"), None);
    }
}
