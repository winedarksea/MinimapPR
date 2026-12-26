//! How a client shows its role and resume tokens when it opens the WebSocket.
//!
//! - Query string (`CONNECT_QUERY_*`): native clients. Always accepted.
//! - `Sec-WebSocket-Protocol`: browsers. They cannot set other headers on a
//!   WebSocket, and Chromium prints the address in its console when a
//!   connection fails, so a token must not be in the address there.
//!
//! The relay answers with `RELAY_SUBPROTOCOL` alone, never with a token.

pub const SUBPROTOCOL_HEADER_NAME: &str = "Sec-WebSocket-Protocol";
/// A browser drops the connection unless one offered name comes back.
pub const RELAY_SUBPROTOCOL: &str = "mmp-relay-v1";
const ROLE_TOKEN_SUBPROTOCOL_PREFIX: &str = "mmp-role-token.";
const RESUME_TOKEN_SUBPROTOCOL_PREFIX: &str = "mmp-resume-token.";

#[derive(Clone, PartialEq, Eq)]
pub struct ConnectCredentials {
    pub role_token: String,
    pub resume_token: Option<String>,
}

impl ConnectCredentials {
    /// Names to offer. Tokens are hex, which every subprotocol name may hold.
    pub fn offered_subprotocols(&self) -> Vec<String> {
        let mut offered = vec![
            RELAY_SUBPROTOCOL.to_string(),
            format!("{ROLE_TOKEN_SUBPROTOCOL_PREFIX}{}", self.role_token),
        ];
        if let Some(resume_token) = &self.resume_token {
            offered.push(format!("{RESUME_TOKEN_SUBPROTOCOL_PREFIX}{resume_token}"));
        }
        offered
    }

    /// `None` when the header does not carry a role token this way: the
    /// caller then reads the query string.
    pub fn from_subprotocol_header(header: &str) -> Option<Self> {
        let offered: Vec<&str> = header.split(',').map(str::trim).collect();
        let token_after = |prefix: &str| offered.iter().find_map(|name| name.strip_prefix(prefix)).map(str::to_string);
        if !offered.contains(&RELAY_SUBPROTOCOL) {
            return None;
        }
        Some(Self {
            role_token: token_after(ROLE_TOKEN_SUBPROTOCOL_PREFIX)?,
            resume_token: token_after(RESUME_TOKEN_SUBPROTOCOL_PREFIX),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(credentials: &ConnectCredentials) -> Option<ConnectCredentials> {
        ConnectCredentials::from_subprotocol_header(&credentials.offered_subprotocols().join(", "))
    }

    #[test]
    fn both_tokens_survive_the_header() {
        let first = ConnectCredentials { role_token: "0a1b".to_string(), resume_token: None };
        let resumed = ConnectCredentials { resume_token: Some("ff00".to_string()), ..first.clone() };
        assert!(round_trip(&first) == Some(first));
        assert!(round_trip(&resumed) == Some(resumed));
    }

    #[test]
    fn other_headers_leave_the_query_string_in_charge() {
        for header in ["", "chat", RELAY_SUBPROTOCOL, "mmp-role-token.0a1b"] {
            assert!(ConnectCredentials::from_subprotocol_header(header).is_none(), "{header}");
        }
    }
}
