//! One readable line for a refused request.

use gloo_net::http::Response;
use serde_json::Value;

const REASON_MAX_CHARACTERS: usize = 200;

/// "HTTP 503: busy"; the status alone when the body gives no reason.
pub async fn http_failure_text(response: Response) -> String {
    let status = response.status();
    failure_line(status, &response.text().await.unwrap_or_default())
}

pub(super) fn failure_line(status: u16, body: &str) -> String {
    let detail = match serde_json::from_str::<Value>(body) {
        Ok(json) => match json.get("detail") {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Array(problems)) => {
                problems.iter().map(validation_problem).collect::<Vec<_>>().join("; ")
            }
            Some(structured) => structured.to_string(),
            None => String::new(),
        },
        // A proxy's HTML page tells the reader nothing.
        Err(_) if body.trim_start().starts_with('<') => String::new(),
        Err(_) => body.trim().to_string(),
    };
    let detail = match detail.char_indices().nth(REASON_MAX_CHARACTERS) {
        Some((end, _)) => format!("{}…", &detail[..end]),
        None => detail,
    };
    if detail.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {detail}")
    }
}

/// A refused field (422) as "review_notes: too long". It also carries the whole input, which the
/// reader has in front of them already.
fn validation_problem(problem: &Value) -> String {
    let Some(message) = problem.get("msg").and_then(Value::as_str) else {
        return problem.to_string();
    };
    match problem.get("loc").and_then(Value::as_array).and_then(|location| location.last()).and_then(Value::as_str) {
        Some(field) => format!("{field}: {message}"),
        None => message.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::failure_line;

    #[test]
    fn a_refusal_is_never_empty() {
        assert_eq!(failure_line(503, ""), "HTTP 503");
        assert_eq!(failure_line(503, "<html>Bad gateway</html>"), "HTTP 503");
        assert_eq!(failure_line(503, r#"{"detail":"busy"}"#), "HTTP 503: busy");
        assert_eq!(failure_line(422, r#"{"detail":[{"msg":"x"}]}"#), "HTTP 422: x");
        assert_eq!(failure_line(500, "plain reason\n"), "HTTP 500: plain reason");
    }

    #[test]
    fn a_refusal_stays_short_and_does_not_repeat_the_input() {
        let refused = r#"{"detail":[{"loc":["body","review_notes"],"msg":"too long","input":"my notes"}]}"#;
        assert_eq!(failure_line(422, refused), "HTTP 422: review_notes: too long");
        assert!(failure_line(500, &"é".repeat(5000)).chars().count() < 220);
    }
}
