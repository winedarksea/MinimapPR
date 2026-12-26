use crate::state::{CopItemKind, CopSelection};

pub fn short_id(value: &str, width: usize) -> String {
    value.chars().take(width).collect()
}

pub fn cop_sidebar_element_id(kind: CopItemKind, id: &str) -> String {
    let mut escaped_id = String::with_capacity(id.len());
    for ch in id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            escaped_id.push(ch);
        } else {
            escaped_id.push('_');
        }
    }
    format!("cop-{}-{escaped_id}", kind.as_js_kind())
}

pub fn is_cop_item_selected(selection: &Option<CopSelection>, kind: CopItemKind, id: &str) -> bool {
    selection
        .as_ref()
        .is_some_and(|selected| selected.kind == kind && selected.id == id)
}

pub fn format_age_seconds(total_seconds: u64) -> String {
    if total_seconds < 60 {
        format!("{total_seconds}s")
    } else if total_seconds < 3_600 {
        format!("{}m {:02}s", total_seconds / 60, total_seconds % 60)
    } else {
        format!(
            "{}h {:02}m",
            total_seconds / 3_600,
            (total_seconds % 3_600) / 60
        )
    }
}

pub fn health_chip_class(health: &str) -> &'static str {
    match health {
        "online" => "health-chip online",
        "degraded" => "health-chip degraded",
        "offline" => "health-chip offline",
        _ => "health-chip unknown",
    }
}

pub fn track_status_chip_class(status: Option<&str>) -> &'static str {
    match status {
        Some("active") | Some("confirmed") => "health-chip online",
        Some("coasting") => "health-chip degraded",
        Some("lost") | Some("dropped") => "health-chip offline",
        _ => "health-chip unknown",
    }
}

pub fn track_status_label(status: Option<&str>) -> &'static str {
    match status {
        Some("active") => "ACT",
        Some("confirmed") => "CFM",
        Some("coasting") => "CST",
        Some("lost") => "LST",
        Some("dropped") => "DRP",
        _ => "UNK",
    }
}

pub fn severity_badge_class(severity: &str) -> &'static str {
    match severity {
        "critical" | "high" => "tone-badge danger",
        "medium" | "warn" => "tone-badge warn",
        "low" | "normal" => "tone-badge info",
        _ => "tone-badge neutral",
    }
}

pub fn alert_status_badge_class(status: &str) -> &'static str {
    match status {
        "acknowledged" => "tone-badge ok",
        "dismissed" => "tone-badge neutral",
        "action_failed" => "tone-badge danger",
        "sent" => "tone-badge warn",
        _ => "tone-badge neutral",
    }
}
