//! Host only: which relayed peers have the Field web page open.
//!
//! The page shares relay, code and session key with the app but no message
//! format, so it never answers and would be synced with for ever. Its own
//! messages give it away.

use std::collections::BTreeSet;

#[derive(Debug, Default)]
pub(crate) struct BrowserPeers {
    connected_peer_ids: BTreeSet<u32>,
    /// Outlives the connection: a peer id is bound to one program.
    browser_peer_ids: BTreeSet<u32>,
    /// A page that wrote gets one more envelope: the envelope is how it learns
    /// that this host is the app.
    a_browser_awaits_an_envelope: bool,
}

impl BrowserPeers {
    pub fn on_connected(&mut self, connected_peer_ids: &[u32]) {
        self.connected_peer_ids = connected_peer_ids.iter().copied().collect();
    }

    pub fn on_peer_joined(&mut self, peer_id: u32) {
        self.connected_peer_ids.insert(peer_id);
    }

    pub fn on_peer_left(&mut self, peer_id: u32) {
        self.connected_peer_ids.remove(&peer_id);
    }

    /// True when this peer was not known to be a browser.
    pub fn on_page_message(&mut self, peer_id: u32) -> bool {
        self.a_browser_awaits_an_envelope = true;
        self.browser_peer_ids.insert(peer_id)
    }

    pub fn is_browser(&self, peer_id: u32) -> bool {
        self.browser_peer_ids.contains(&peer_id)
    }

    /// Whether a broadcast has any use. With nobody connected it goes out as
    /// before: a peer may be on its way in.
    pub fn broadcast_is_useful(&self, fits_one_frame: bool) -> bool {
        self.connected_peer_ids.is_empty()
            || !self.connected_peer_ids.is_subset(&self.browser_peer_ids)
            || (self.a_browser_awaits_an_envelope && fits_one_frame)
    }

    /// The page recognises only an envelope that came in one frame.
    pub fn on_broadcast_queued(&mut self, fits_one_frame: bool) {
        if fits_one_frame {
            self.a_browser_awaits_an_envelope = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u32 = 0x8000_0001;
    const PHONE: u32 = 0x2222_0002;

    #[test]
    fn a_page_gets_one_envelope_per_message_and_a_phone_gets_all() {
        let mut peers = BrowserPeers::default();
        assert!(peers.broadcast_is_useful(true), "nobody connected yet");
        peers.on_connected(&[PAGE]);
        assert!(peers.broadcast_is_useful(true), "not known to be a page yet");
        assert!(peers.on_page_message(PAGE));
        assert!(!peers.broadcast_is_useful(false) && peers.broadcast_is_useful(true));
        peers.on_broadcast_queued(true);
        assert!(!peers.broadcast_is_useful(true));
        assert!(!peers.on_page_message(PAGE), "known already");
        assert!(peers.broadcast_is_useful(true), "it asked again");
        peers.on_broadcast_queued(true);
        peers.on_peer_joined(PHONE);
        assert!(peers.broadcast_is_useful(true) && peers.broadcast_is_useful(false));
        peers.on_peer_left(PHONE);
        assert!(!peers.broadcast_is_useful(true));
        peers.on_connected(&[PAGE]);
        assert!(!peers.broadcast_is_useful(true), "still a page after a reconnect");
    }
}
