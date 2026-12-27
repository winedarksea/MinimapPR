//! Tests of `review_drafts`.

use super::*;

fn saved(label: &str, notes: Option<&str>) -> SavedReview {
    SavedReview {
        label: Some(label.to_string()),
        review_state: ReviewState::Unreviewed,
        review_notes: notes.map(str::to_string),
        ..SavedReview::default()
    }
}

#[test]
fn nothing_can_be_typed_or_sent_before_the_record_is_loaded() {
    let mut drafts = ReviewDrafts::default();
    assert_eq!(drafts.status("a"), ReviewDraftStatus::NotLoaded);
    assert!(!drafts.edit("a", |draft| draft.notes = "lost".to_string()));
    assert_eq!(drafts.begin_save("a", ReviewState::Confirmed), None);
    assert_eq!(drafts.draft("a"), None);

    assert!(!drafts.can_submit("a"));

    drafts.load_succeeded("a", SavedReview::default());
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Loaded);
    assert_eq!(drafts.draft("a").unwrap().label, "");
}

#[test]
fn two_detections_never_share_a_draft() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.load_succeeded("b", saved("American Robin", None));
    drafts.edit("a", |draft| draft.label = "Song Sparrow".to_string());
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Dirty);
    assert_eq!(drafts.status("b"), ReviewDraftStatus::Loaded);
    assert_eq!(drafts.draft("b").unwrap().label, "American Robin");
    assert_eq!(drafts.begin_save("a", ReviewState::Confirmed).unwrap().label, "Song Sparrow");
    assert!(drafts.can_submit("b"));
}

#[test]
fn a_failed_save_keeps_the_draft_and_sends_the_same_one_again() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.notes = "irregular chirr".to_string());
    let first = drafts.begin_save("a", ReviewState::Confirmed).unwrap();
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Saving);
    assert_eq!(drafts.begin_save("a", ReviewState::Confirmed), None);
    drafts.save_failed("a", "HTTP 503");
    assert_eq!(drafts.status("a"), ReviewDraftStatus::SaveFailed { reason: "HTTP 503".to_string() });
    assert_eq!(drafts.begin_save("a", ReviewState::Confirmed), Some(first));
}

#[test]
fn a_reload_updates_an_untouched_draft_and_keeps_a_changed_one() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.load_succeeded("a", saved("American Robin", Some("from another device")));
    assert_eq!(drafts.draft("a").unwrap().notes, "from another device");
    drafts.edit("a", |draft| draft.notes = "mine".to_string());
    drafts.load_succeeded("a", saved("American Robin", Some("later")));
    assert_eq!(drafts.draft("a").unwrap().notes, "mine");
    assert_eq!(drafts.saved("a").unwrap().review_notes.as_deref(), Some("later"));
}

#[test]
fn a_newer_record_updates_what_was_not_edited_and_reports_a_clash() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.label = "Song Sparrow".to_string());
    let elsewhere = SavedReview {
        review_label: Some("Veery".to_string()),
        review_updated_ns: Some(5),
        ..saved("American Robin", Some("from the phone"))
    };
    drafts.load_succeeded("a", elsewhere.clone());
    let draft = drafts.draft("a").unwrap();
    assert_eq!((draft.label.as_str(), draft.notes.as_str()), ("Song Sparrow", "from the phone"));
    assert_eq!(drafts.fields_changed_elsewhere("a"), [ReviewField::Label]);
    // The same record again keeps the notice; taking over the other value ends it.
    drafts.load_succeeded("a", elsewhere);
    assert_eq!(drafts.fields_changed_elsewhere("a"), [ReviewField::Label]);
    drafts.edit("a", |draft| draft.label = "Veery".to_string());
    assert!(drafts.fields_changed_elsewhere("a").is_empty());
}

#[test]
fn after_a_failed_save_a_newer_record_still_reaches_untouched_fields() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.label = "Song Sparrow".to_string());
    drafts.begin_save("a", ReviewState::Confirmed);
    drafts.save_failed("a", "HTTP 503");
    drafts.load_succeeded("a", saved("American Robin", Some("from the phone")));
    assert_eq!(drafts.begin_save("a", ReviewState::Confirmed).unwrap().notes, "from the phone");
}

#[test]
fn a_save_shows_the_servers_answer_but_not_over_what_was_typed_meanwhile() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.notes = " spaced ".to_string());
    drafts.begin_save("a", ReviewState::Confirmed);
    drafts.save_succeeded("a", saved("American Robin", Some("spaced")));
    assert_eq!(drafts.draft("a").unwrap().notes, "spaced");
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Loaded);

    drafts.begin_save("a", ReviewState::Confirmed);
    drafts.edit("a", |draft| draft.notes = "more".to_string());
    drafts.save_succeeded("a", saved("American Robin", Some("spaced")));
    assert_eq!(drafts.draft("a").unwrap().notes, "more");
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Dirty);
}

/// What the server holds after another client, or an unanswered save, confirmed a label.
fn confirmed(label: &str, category: &str, notes: Option<&str>, updated_ns: i64) -> SavedReview {
    SavedReview {
        review_state: ReviewState::Confirmed,
        review_label: Some(label.to_string()),
        review_label_category: Some(category.to_string()),
        review_updated_ns: Some(updated_ns),
        ..saved("American Robin", notes)
    }
}

#[test]
fn label_and_category_are_taken_or_kept_together() {
    let edits: [fn(&mut ReviewDraft); 2] =
        [|draft| draft.label = "Song Sparrow".to_string(), |draft| draft.category = "sparrow".to_string()];
    for edit in edits {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.edit("a", edit);
        let mine = drafts.draft("a").unwrap().clone();
        drafts.load_succeeded("a", confirmed("Lawn mower", "machinery", None, 5));
        assert_eq!(drafts.draft("a"), Some(&mine));
        assert_eq!(drafts.fields_changed_elsewhere("a"), [ReviewField::Label]);
    }
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.load_succeeded("a", confirmed("Lawn mower", "machinery", None, 5));
    let draft = drafts.draft("a").unwrap();
    assert_eq!((draft.label.as_str(), draft.category.as_str()), ("Lawn mower", "machinery"));
}

#[test]
fn a_save_with_a_lost_answer_is_found_saved_when_loaded_again() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.notes = "mine ".to_string());
    drafts.begin_save("a", ReviewState::Confirmed);
    drafts.save_failed("a", "connection lost");
    drafts.load_succeeded("a", confirmed("American Robin", "unknown", Some("mine"), 5));
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Loaded);
    assert!(drafts.fields_changed_elsewhere("a").is_empty());
}

#[test]
fn an_edit_after_a_lost_answer_is_sent_again_over_the_own_save_only() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.notes = "mine".to_string());
    drafts.begin_save("a", ReviewState::Confirmed);
    drafts.save_failed("a", "connection lost");
    drafts.edit("a", |draft| draft.notes = "mine and more".to_string());
    drafts.begin_save("a", ReviewState::Confirmed);
    let own = confirmed("American Robin", "unknown", Some("mine"), 5);
    assert_eq!(drafts.save_met_other_review("a", own.clone()), OtherReview::OwnEarlierSave);
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Saving);
    assert_eq!(drafts.saved("a"), Some(&own));

    let theirs = confirmed("Veery", "thrush", Some("theirs"), 6);
    assert_eq!(drafts.save_met_other_review("a", theirs), OtherReview::SomebodyElses);
    let draft = drafts.draft("a").unwrap();
    assert_eq!((draft.label.as_str(), draft.notes.as_str()), ("Veery", "mine and more"));
    assert_eq!(drafts.fields_changed_elsewhere("a"), [ReviewField::Notes]);
    assert!(drafts.status("a") == ReviewDraftStatus::SaveRefused);
    assert!(drafts.can_submit("a"));
}

#[test]
fn the_same_words_with_another_decision_are_not_the_own_save() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.begin_save("a", ReviewState::Rejected);
    drafts.save_failed("a", "HTTP 503");
    drafts.begin_save("a", ReviewState::Rejected);
    let theirs = confirmed("American Robin", "unknown", None, 5);
    assert_eq!(drafts.save_met_other_review("a", theirs), OtherReview::SomebodyElses);
}

#[test]
fn surrounding_space_is_no_change() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", Some("chirr")));
    drafts.edit("a", |draft| draft.notes = "chirr ".to_string());
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Loaded);
    drafts.load_succeeded("a", saved("American Robin", Some("chirr, twice")));
    assert_eq!(drafts.draft("a").unwrap().notes, "chirr, twice");
    assert!(drafts.fields_changed_elsewhere("a").is_empty());
}

#[test]
fn a_record_read_before_the_last_save_does_not_undo_it() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.notes = "mine".to_string());
    drafts.begin_save("a", ReviewState::Confirmed);
    drafts.save_succeeded(
        "a",
        SavedReview { review_updated_ns: Some(5), ..saved("American Robin", Some("mine")) },
    );
    drafts.load_succeeded("a", saved("American Robin", None));
    assert_eq!(drafts.draft("a").unwrap().notes, "mine");
    assert_eq!(drafts.saved("a").unwrap().review_notes.as_deref(), Some("mine"));
}

#[test]
fn a_training_mark_without_a_stored_clip_stays_chosen() {
    let marked = SavedReview { training_example_kind: Some("negative".to_string()), ..saved("Veery", None) };
    assert_eq!(ReviewDraft::from_saved(&marked).training_use, TrainingUse::NegativeExample);
    assert_eq!(ReviewDraft::from_saved(&saved("Veery", None)).training_use, TrainingUse::NotIncluded);
}

#[test]
fn a_saved_review_decodes_from_the_detection_record_and_fills_the_draft() {
    let record: SavedReview = serde_json::from_value(serde_json::json!({
        "id": "a", "label": "American Robin", "label_category": "wildlife",
        "review_state": "confirmed", "review_label": "Song Sparrow", "review_label_category": "bird",
        "review_notes": null, "promote_to_training": true, "training_example_kind": "negative",
    }))
    .unwrap();
    assert_eq!(record.review_state, ReviewState::Confirmed);
    let draft = ReviewDraft::from_saved(&record);
    assert_eq!((draft.label.as_str(), draft.category.as_str()), ("Song Sparrow", "bird"));
    assert_eq!(draft.training_use, TrainingUse::NegativeExample);
}

/// Confirmed with a note, and no answer came.
fn unanswered_confirmation() -> ReviewDrafts {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.edit("a", |draft| draft.notes = "mine".to_string());
    drafts.begin_save("a", ReviewState::Confirmed);
    drafts.save_unanswered("a", "no answer within 20 s");
    drafts
}

#[test]
fn loading_the_record_again_tells_whether_an_unanswered_save_was_stored() {
    let mut drafts = unanswered_confirmation();
    assert!(matches!(drafts.status("a"), ReviewDraftStatus::SaveUnanswered { .. }));
    assert!(drafts.can_submit("a") && drafts.would_lose_entries());
    drafts.load_succeeded("a", confirmed("American Robin", "unknown", Some("mine"), 5));
    assert_eq!(drafts.status("a"), ReviewDraftStatus::Loaded);
    assert!(!drafts.would_lose_entries());

    let mut drafts = unanswered_confirmation();
    drafts.load_succeeded("a", saved("American Robin", None));
    assert_eq!(drafts.status("a"), ReviewDraftStatus::SaveFailed { reason: NOT_STORED_REASON.to_string() });
    assert_eq!(drafts.draft("a").unwrap().notes, "mine");
}

#[test]
fn an_unanswered_save_that_was_stored_after_all_is_recognised_when_sent_again() {
    let mut drafts = unanswered_confirmation();
    drafts.load_succeeded("a", saved("American Robin", None));
    drafts.begin_save("a", ReviewState::Confirmed);
    let stored_late = confirmed("American Robin", "unknown", Some("mine"), 5);
    assert_eq!(drafts.save_met_other_review("a", stored_late), OtherReview::OwnEarlierSave);
}

#[test]
fn only_a_label_left_over_from_a_rejection_is_no_loss() {
    let mut drafts = ReviewDrafts::default();
    drafts.load_succeeded("a", SavedReview { review_state: ReviewState::Rejected, ..saved("Robin", None) });
    drafts.load_succeeded("b", SavedReview { review_state: ReviewState::Confirmed, ..saved("Robin", None) });
    assert!(!drafts.would_lose_entries());
    drafts.edit("a", |draft| draft.label = "Veery".to_string());
    assert!(!drafts.would_lose_entries());
    drafts.edit("a", |draft| draft.notes = "typed later".to_string());
    assert!(drafts.has_changes_a_save_would_keep("a"));
    drafts.edit("b", |draft| draft.label = "Veery".to_string());
    assert!(drafts.has_changes_a_save_would_keep("b"));
}

fn rejected_elsewhere() -> SavedReview {
    SavedReview {
        review_state: ReviewState::Rejected,
        review_updated_ns: Some(5),
        ..saved("American Robin", None)
    }
}

#[test]
fn a_check_that_finds_another_review_is_a_refusal() {
    let mut drafts = unanswered_confirmation();
    let theirs = rejected_elsewhere();
    drafts.load_succeeded("a", theirs.clone());
    assert_eq!(drafts.status("a"), ReviewDraftStatus::SaveRefused);
    assert_eq!(drafts.draft("a").unwrap().notes, "mine");
    drafts.load_succeeded("a", theirs);
    assert_eq!(drafts.status("a"), ReviewDraftStatus::SaveRefused);
}

#[test]
fn leaving_a_refused_decision_keeps_only_what_was_typed() {
    let refused = |notes: Option<&str>| {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.edit("a", |draft| draft.notes = notes.unwrap_or_default().to_string());
        drafts.begin_save("a", ReviewState::Confirmed);
        drafts.save_met_other_review("a", rejected_elsewhere());
        drafts
    };
    let mut drafts = refused(None);
    assert!(!drafts.would_lose_entries());
    drafts.leave_refused_decision("a");
    assert_eq!((drafts.status("a"), drafts.unfinished()), (ReviewDraftStatus::Loaded, Vec::new()));

    let mut drafts = refused(Some("mine"));
    drafts.leave_refused_decision("a");
    assert!(drafts.would_lose_entries());
    assert_eq!(drafts.unfinished()[0].label, "American Robin");
    drafts.discard("a");
    assert!(!drafts.would_lose_entries() && drafts.unfinished().is_empty());
}

#[test]
fn the_newer_of_the_stored_review_and_the_live_record_counts() {
    let state_with = |stored_ns: Option<i64>, live_ns: Option<i64>| {
        let mut drafts = ReviewDrafts::default();
        let stored = SavedReview {
            review_state: ReviewState::Rejected,
            review_updated_ns: stored_ns,
            ..saved("American Robin", None)
        };
        drafts.load_succeeded("a", stored);
        drafts.newest_review_state("a", ReviewState::Confirmed, live_ns)
    };
    assert_eq!(state_with(None, Some(5)), ReviewState::Confirmed, "reviewed elsewhere since");
    assert_eq!(state_with(Some(4), Some(5)), ReviewState::Confirmed);
    assert_eq!(state_with(Some(5), Some(4)), ReviewState::Rejected, "reviewed here, not polled yet");
    assert_eq!(state_with(Some(5), None), ReviewState::Rejected);
    let empty = ReviewDrafts::default();
    assert_eq!(empty.newest_review_state("a", ReviewState::Confirmed, None), ReviewState::Confirmed);
}
