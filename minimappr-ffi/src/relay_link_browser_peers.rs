//! Host only: which relayed peers have the Field web page open.
//!
//! The page shares relay, code and session key with the app but no message
//! format, so it never answers and would be synced with for ever. Its own
//! messages give it away.

use std::collections::BTreeSet;

#[derive(Debug, Default)]
pub(crate) struct BrowserPeers {
    connected_peer_ids: BTreeSet<u32>,
    was_connected_before: bool,
    /// After a reconnect to a relay too old to list who is connected: a phone
    /// that stayed up is never announced.
    others_may_be_connected: bool,
    /// Outlives the connection: a peer id is bound to one program.
    browser_peer_ids: BTreeSet<u32>,
    /// A page that wrote gets one more envelope: the envelope is how it learns
    /// that this host is the app.
    a_browser_awaits_an_envelope: bool,
}

impl BrowserPeers {
    /// `None`: an older relay that does not say who is connected.
    pub fn on_connected(&mut self, connected_peer_ids: Option<&[u32]>) {
        self.others_may_be_connected = self.was_connected_before && connected_peer_ids.is_none();
        self.connected_peer_ids = connected_peer_ids.unwrap_or_default().iter().copied().collect();
        self.was_connected_before = true;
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

    /// Withheld only when every connected peer is known to be a browser. With
    /// nobody connected it goes out as before: a peer may be on its way in.
    pub fn broadcast_is_useful(&self, fits_one_frame: bool) -> bool {
        self.others_may_be_connected
            || self.connected_peer_ids.is_empty()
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

    /// The phone stayed connected while the host's socket dropped, and the
    /// relay does not say so; the page is announced or writes again.
    #[test]
    fn after_a_reconnect_without_a_peer_list_nothing_is_withheld() {
        let mut peers = BrowserPeers::default();
        peers.on_connected(None);
        peers.on_peer_joined(PAGE);
        peers.on_page_message(PAGE);
        peers.on_broadcast_queued(true);
        assert!(!peers.broadcast_is_useful(true), "everyone who joined was announced");
        peers.on_connected(None);
        peers.on_peer_joined(PAGE);
        peers.on_page_message(PAGE);
        peers.on_broadcast_queued(true);
        assert!(peers.broadcast_is_useful(true) && peers.broadcast_is_useful(false));
        peers.on_connected(Some(&[PAGE]));
        assert!(!peers.broadcast_is_useful(true), "this relay lists them");
    }

    #[test]
    fn a_host_that_reconnects_while_alone_still_withholds_from_a_page_that_joins_later() {
        let mut peers = BrowserPeers::default();
        peers.on_connected(Some(&[]));
        peers.on_connected(Some(&[]));
        peers.on_peer_joined(PAGE);
        peers.on_page_message(PAGE);
        peers.on_broadcast_queued(true);
        assert!(!peers.broadcast_is_useful(true) && !peers.broadcast_is_useful(false));
    }

    const PAGE: u32 = 0x8000_0001;
    const PHONE: u32 = 0x2222_0002;

    #[test]
    fn a_page_gets_one_envelope_per_message_and_a_phone_gets_all() {
        let mut peers = BrowserPeers::default();
        assert!(peers.broadcast_is_useful(true), "nobody connected yet");
        peers.on_connected(Some(&[PAGE]));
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
        peers.on_connected(Some(&[PAGE]));
        assert!(!peers.broadcast_is_useful(true), "still a page after a reconnect");
    }
}
