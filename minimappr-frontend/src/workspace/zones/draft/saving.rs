//! What a save does to the draft: it is locked meanwhile, and remembers what was not answered.

use super::{SaveStep, ZoneDraft, ZoneDraftPurpose};
use crate::api::{is_same_zone_id, SaveOffer};
use crate::state::ZoneSpec;
use crate::workspace::zones::usage::UsageSentence;

impl ZoneDraft {
    /// From here on nothing changes until the methods below or the end of the draft.
    pub fn begin_save(&mut self) {
        self.clear_problem();
        self.step = SaveStep::Saving;
    }

    pub fn ask_for_confirmation(&mut self, sentences: Vec<UsageSentence>) {
        self.step = SaveStep::NeedsConfirmation(sentences);
    }

    pub fn save_failed(&mut self, reason: String) {
        self.step = SaveStep::Editing;
        self.offer = None;
        self.problem = Some(reason);
        if self.unanswered.sent.is_empty() {
            // Seen during this save, which did not store it: somebody else's zone.
            self.unanswered.seen_stored = None;
        }
    }

    pub fn save_unanswered(&mut self, sent: ZoneSpec, reason: String) {
        self.unanswered.sent.push(sent);
        self.save_failed(reason);
    }

    pub fn ask_first(&mut self, offer: SaveOffer, reason: String) {
        self.save_failed(reason);
        self.offer = Some(offer);
    }

    /// Someone else changed the outline meanwhile. After the warning, saving again replaces theirs.
    pub fn outline_changed_elsewhere(&mut self, stored: &ZoneSpec, reason: String) {
        if let ZoneDraftPurpose::Reshape { known_polygon, .. } = &mut self.purpose {
            *known_polygon = stored.polygon_geo.clone();
        }
        self.save_failed(reason);
    }

    /// This draft after the person chose what is offered. A copy: until its save is answered,
    /// what is known about the first attempt must not be forgotten.
    pub fn with_offer_taken(&self, new_id: String) -> Option<Self> {
        let offer = self.offer.filter(|_| !self.is_saving())?;
        let mut taken = self.clone();
        let ZoneDraftPurpose::NewZone(details) = &mut taken.purpose else { return None };
        taken.unanswered.seen_stored = None;
        if offer == SaveOffer::SaveAsAnotherZone {
            // An ID typed for this zone is kept.
            if self.unanswered.has_sent_id(&details.id) {
                details.id = new_id;
            }
            taken.unanswered.sent.clear();
        }
        Some(taken)
    }

    /// The choice stays open.
    pub fn offer_failed(&mut self, reason: String) {
        self.problem = Some(reason);
    }

    /// The zone among `stored` that an attempt to create this one may have stored, unless known.
    pub fn newly_seen_among<'a>(&self, stored: &'a [ZoneSpec]) -> Option<&'a ZoneSpec> {
        let details = self.new_zone_details()?;
        // The save under way counts too: the zone can be seen, and deleted, before its answer is overdue.
        let may_be_own =
            |id: &str| self.unanswered.has_sent_id(id) || (self.is_saving() && is_same_zone_id(id, &details.id));
        stored.iter().find(|zone| may_be_own(&zone.id)).filter(|zone| self.unanswered.seen_stored.as_ref() != Some(*zone))
    }

    pub fn note_seen_stored(&mut self, zone: ZoneSpec) {
        self.unanswered.seen_stored = Some(zone);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{named_square, pond};
    use super::super::*;

    fn created(draft: &ZoneDraft) -> (ZoneSpec, UnansweredSaves) {
        match draft.change_to_save() {
            Ok(Some(ZoneChange::Create { zone, unanswered })) => (zone, unanswered),
            other => panic!("expected a new zone: {other:?}"),
        }
    }

    fn unanswered_square() -> (ZoneDraft, ZoneSpec) {
        let mut draft = named_square();
        let sent = created(&draft).0;
        draft.begin_save();
        draft.save_unanswered(sent.clone(), "no answer".to_string());
        (draft, sent)
    }

    #[test]
    fn a_new_zone_remembers_only_what_was_not_answered() {
        let mut draft = named_square();
        draft.begin_save();
        draft.save_failed("HTTP 422".to_string());
        assert_eq!(created(&draft).1.sent, [], "refused, so not stored");
        let (draft, sent) = unanswered_square();
        assert_eq!(created(&draft).1.sent, [sent]);
    }

    #[test]
    fn a_taken_offer_leaves_the_draft_as_it_was() {
        let (mut draft, _) = unanswered_square();
        assert_eq!(draft.with_offer_taken("zone-2".to_string()), None, "nothing is offered yet");
        draft.ask_first(SaveOffer::SaveAsAnotherZone, "look".to_string());
        let before = draft.clone();
        let (zone, unanswered) = created(&draft.with_offer_taken("zone-2".to_string()).unwrap());
        assert_eq!((zone.id.as_str(), unanswered), ("zone-2", UnansweredSaves::default()));
        assert_eq!(draft, before);
        draft.edit_details(|details| details.id = "yard".to_string());
        assert_eq!(draft.offer(), None);
        assert_eq!(created(&draft).1.sent.len(), 1, "typing an ID is not the explicit step");
        draft.ask_first(SaveOffer::SaveAsAnotherZone, "look".to_string());
        assert_eq!(created(&draft.with_offer_taken("zone-2".to_string()).unwrap()).0.id, "yard");
        draft.offer_failed("no size".to_string());
        assert_eq!((draft.problem(), draft.offer()), (Some("no size"), Some(SaveOffer::SaveAsAnotherZone)));
    }

    #[test]
    fn a_zone_counts_as_seen_once_an_attempt_may_have_stored_it() {
        let own = |sent: &ZoneSpec| ZoneSpec { created_ns: Some(1), id: sent.id.to_uppercase(), ..sent.clone() };
        let sent = created(&named_square()).0;
        let stored = [pond(), own(&sent)];
        let mut draft = named_square();
        assert_eq!(draft.newly_seen_among(&stored), None, "nothing was sent");
        draft.begin_save();
        assert_eq!(draft.newly_seen_among(&stored), Some(&stored[1]), "before the answer is overdue");
        draft.note_seen_stored(stored[1].clone());
        assert_eq!(draft.newly_seen_among(&stored), None, "known");
        let mut refused = draft.clone();
        refused.save_failed("HTTP 422".to_string());
        assert_eq!(created(&refused).1, UnansweredSaves::default(), "somebody else's");
        draft.save_unanswered(sent.clone(), "no answer".to_string());
        assert_eq!(created(&draft).1.seen_stored, Some(stored[1].clone()));

        draft.ask_first(SaveOffer::CreateAgain, "deleted".to_string());
        let (zone, unanswered) = created(&draft.with_offer_taken("zone-2".to_string()).unwrap());
        assert_eq!((zone.id.as_str(), unanswered.sent.len(), unanswered.seen_stored), ("zone-1", 1, None));
    }

    #[test]
    fn only_a_changed_draft_would_be_lost() {
        assert!(!ZoneDraft::new_zone("zone-1".to_string()).has_changes());
        assert!(named_square().has_changes());
        let mut draft = ZoneDraft::reshape(&pond());
        assert!(!draft.has_changes());
        draft.apply(OutlineEvent::Insert(1, [39.9999, -88.0]));
        assert!(draft.has_changes());
        draft.apply(OutlineEvent::Remove(1));
        assert!(!draft.has_changes(), "back as it was");
        draft.save_unanswered(pond(), "no answer".to_string());
        assert!(draft.has_changes());
        assert!(draft.change_to_save().unwrap().is_some(), "the server may hold another outline");
    }

    #[test]
    fn nothing_changes_the_draft_during_a_save_and_a_failed_one_keeps_it() {
        let mut draft = named_square();
        let before = draft.clone();
        draft.begin_save();
        let saving = draft.clone();
        for event in [
            OutlineEvent::Add([1.0, 1.0]),
            OutlineEvent::Insert(1, [1.0, 1.0]),
            OutlineEvent::Move(0, [1.0, 1.0]),
            OutlineEvent::Select(2),
            OutlineEvent::Remove(0),
        ] {
            draft.apply(event);
        }
        draft.place_square(StarterSquare { center: [40.0, -88.0], half_width_m: 200.0 });
        draft.set_square_size_problem(Some("Half-width: enter a number".to_string()));
        draft.edit_details(|details| details.name = "Other".to_string());
        draft.back_to_drawing();
        assert_eq!(draft, saving);
        draft.save_failed("HTTP 500".to_string());
        assert_eq!((&draft.points, &draft.purpose, draft.square), (&before.points, &before.purpose, before.square));
        assert!(!draft.is_saving());
        assert_eq!(draft.problem.as_deref(), Some("HTTP 500"));
        draft.step = SaveStep::NeedsConfirmation(vec![]);
        draft.apply(OutlineEvent::Move(0, [39.9, -88.1]));
        assert_eq!(draft.step, SaveStep::Editing, "another outline needs another confirmation");
    }
}
