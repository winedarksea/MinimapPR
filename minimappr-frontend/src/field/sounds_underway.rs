//! Which of this phone's sounds the relay may still turn down.
//!
//! The relay says that it dropped a frame and for whom, not which one. It
//! says nothing about frames that passed. So a sound is underway for a short
//! while after it was sent, and only then can a refusal be about it.

use super::field_configuration::RELAY_REFUSES_A_SOUND_WITHIN_MILLISECONDS;

#[derive(Debug, Clone, Copy, PartialEq)]
struct SentSound {
    recipient_peer_id: u32,
    sent_at_milliseconds: f64,
}

#[derive(Debug, Default)]
pub struct SoundsUnderway {
    sent: Vec<SentSound>,
}

impl SoundsUnderway {
    pub fn on_sent(&mut self, recipient_peer_id: u32, now_milliseconds: f64) {
        self.sent.push(SentSound { recipient_peer_id, sent_at_milliseconds: now_milliseconds });
    }

    /// Sounds queued while the relay was away leave only now.
    pub fn on_connected(&mut self, now_milliseconds: f64) {
        for sound in &mut self.sent {
            sound.sent_at_milliseconds = now_milliseconds;
        }
    }

    /// True when the refused frame may have been a sound. All sounds to that
    /// recipient end here, so that only one sent later can count as passed.
    pub fn on_refused(&mut self, recipient_peer_id: Option<u32>) -> bool {
        let count_before = self.sent.len();
        self.sent.retain(|sound| recipient_peer_id.is_some_and(|refused| refused != sound.recipient_peer_id));
        self.sent.len() < count_before
    }

    /// True when a sound got through: no refusal came in time.
    pub fn take_passed(&mut self, now_milliseconds: f64) -> bool {
        let count_before = self.sent.len();
        // The absolute value: the phone's clock may be set back meanwhile.
        self.sent.retain(|sound| (now_milliseconds - sound.sent_at_milliseconds).abs() < RELAY_REFUSES_A_SOUND_WITHIN_MILLISECONDS);
        self.sent.len() < count_before
    }
}

#[cfg(test)]
mod tests {
    use minimappr_relay_wire::BROADCAST_PEER_ID;

    use super::*;

    const LEFT_JOINER: u32 = 0x8000_0001;

    #[test]
    fn only_a_refusal_that_can_be_about_a_sound_counts() {
        let mut sounds = SoundsUnderway::default();
        assert!(!sounds.on_refused(Some(BROADCAST_PEER_ID)), "a heartbeat");
        sounds.on_sent(BROADCAST_PEER_ID, 0.0);
        assert!(!sounds.on_refused(Some(LEFT_JOINER)), "a reply to someone who has just left");
        assert!(sounds.on_refused(Some(BROADCAST_PEER_ID)));
        assert!(!sounds.on_refused(Some(BROADCAST_PEER_ID)), "said once");
        sounds.on_sent(BROADCAST_PEER_ID, 0.0);
        assert!(sounds.on_refused(None), "the relay could not read for whom it was");
    }

    #[test]
    fn a_sound_has_passed_when_no_refusal_came_in_time() {
        let mut sounds = SoundsUnderway::default();
        sounds.on_sent(1, 0.0);
        sounds.on_connected(60_000.0);
        assert!(!sounds.take_passed(60_100.0), "it was queued until the relay came back");
        assert!(sounds.take_passed(60_000.0 + RELAY_REFUSES_A_SOUND_WITHIN_MILLISECONDS));
        assert!(!sounds.take_passed(120_000.0));
        sounds.on_sent(1, 0.0);
        sounds.on_sent(1, 1.0);
        assert!(sounds.on_refused(Some(1)));
        assert!(!sounds.take_passed(60_000.0), "the one before the refused one proves nothing");
    }
}
