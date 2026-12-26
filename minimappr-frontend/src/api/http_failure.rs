//! One readable line for a refused request.

use gloo_net::http::Response;

/// "HTTP 503: busy"; the status alone when the body gives no reason.
pub async fn http_failure_text(response: Response) -> String {
    let status = response.status();
    failure_line(status, &response.text().await.unwrap_or_default())
}

fn failure_line(status: u16, body: &str) -> String {
    let detail = match serde_json::from_str::<serde_json::Value>(body) {
        Ok(json) => match json.get("detail") {
            Some(serde_json::Value::String(text)) => text.clone(),
            Some(structured) => structured.to_string(),
            None => String::new(),
        },
        // A proxy's HTML page tells the reader nothing.
        Err(_) if body.trim_start().starts_with('<') => String::new(),
        Err(_) => body.trim().to_string(),
    };
    if detail.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {detail}")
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
        assert_eq!(failure_line(422, r#"{"detail":[{"msg":"x"}]}"#), r#"HTTP 422: [{"msg":"x"}]"#);
        assert_eq!(failure_line(500, "plain reason\n"), "HTTP 500: plain reason");
    }
}
