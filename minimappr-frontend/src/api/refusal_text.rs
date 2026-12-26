//! Turns the body of a refused request into a sentence for the form that sent it.

use serde_json::Value;

const UNEXPLAINED: &str = "The server refused this without giving a reason";

/// `raw` is what the calls of `crate::api` return as their error: a FastAPI answer
/// (`{"detail": …}`), nothing, or a transport error in plain words.
///
/// Only `detail`, `loc` and `msg` are shown. A validation error can also echo the
/// request (`input`), and that may hold a camera or broker password.
pub fn readable_refusal(raw: &str) -> String {
    let raw = raw.trim();
    if let Ok(answer) = serde_json::from_str::<Value>(raw) {
        return answer.get("detail").and_then(detail_text).unwrap_or_else(|| UNEXPLAINED.to_string());
    }
    // A proxy's error page is no reason, and could repeat the request.
    if raw.is_empty() || raw.starts_with(['<', '{', '[']) {
        return UNEXPLAINED.to_string();
    }
    raw.to_string()
}

fn detail_text(detail: &Value) -> Option<String> {
    match detail {
        Value::String(text) if !text.trim().is_empty() => Some(text.clone()),
        Value::Array(problems) => {
            let texts: Vec<String> = problems.iter().filter_map(problem_text).collect();
            (!texts.is_empty()).then(|| texts.join("; "))
        }
        _ => None,
    }
}

fn problem_text(problem: &Value) -> Option<String> {
    if let Some(text) = problem.as_str() {
        return Some(text.to_string());
    }
    let message = problem.get("msg")?.as_str()?;
    let place: Vec<String> = problem
        .get("loc")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|part| part.as_str() != Some("body"))
        .map(|part| part.as_str().map(str::to_string).unwrap_or_else(|| part.to_string()))
        .collect();
    Some(if place.is_empty() { message.to_string() } else { format!("{}: {message}", place.join(".")) })
}

/// As `readable_refusal`, but never repeats a secret that was just sent.
pub fn readable_refusal_without_secrets(raw: &str, secrets: &[String]) -> String {
    let text = readable_refusal(raw);
    if secrets.iter().any(|secret| !secret.is_empty() && text.contains(secret.as_str())) {
        return "The server refused this. Its reason repeats a password or token, so it is not shown".to_string();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shape_of_refusal_reads_as_a_sentence() {
        assert_eq!(readable_refusal(r#"{"detail":"Node is still active"}"#), "Node is still active");
        assert_eq!(
            readable_refusal(r#"{"detail":["trigger_rms: must be > 0","b: must be a number"]}"#),
            "trigger_rms: must be > 0; b: must be a number"
        );
        assert_eq!(
            readable_refusal(r#"{"detail":[{"loc":["body","position_geo","lat"],"msg":"too large","input":95}]}"#),
            "position_geo.lat: too large"
        );
        assert_eq!(readable_refusal("HTTP 500"), "HTTP 500");
        for unexplained in ["", "  ", "{}", r#"{"detail":null}"#, "<html>secret</html>", "{broken secret"] {
            assert_eq!(readable_refusal(unexplained), UNEXPLAINED, "{unexplained}");
        }
    }

    #[test]
    fn what_was_sent_is_not_repeated() {
        let echo = r#"{"detail":[{"loc":["body"],"msg":"invalid","input":{"transport":{"password":"hunter2"}}}]}"#;
        assert_eq!(readable_refusal(echo), "invalid");
        let quoted = r#"{"detail":"cannot open rtsp://admin:hunter2@camera"}"#;
        assert!(!readable_refusal_without_secrets(quoted, &["hunter2".to_string()]).contains("hunter2"));
        let harmless = r#"{"detail":"host is required"}"#;
        assert_eq!(readable_refusal_without_secrets(harmless, &[String::new()]), "host is required");
    }
}
