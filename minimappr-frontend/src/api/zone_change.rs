//! One change to the stored zones. The server replaces a zone as a whole, so the
//! change is put onto the newest stored copy: what someone else edited meanwhile
//! in the other fields stays.

use super::unanswered_saves::{is_same_zone_id, UnansweredSaves};
use crate::state::ZoneSpec;

/// `unanswered`: earlier attempts at the same change.
#[derive(Clone, Debug, PartialEq)]
pub enum ZoneChange {
    Create { zone: ZoneSpec, unanswered: UnansweredSaves },
    /// `known_name` and `known_polygon` are what the person saw when they began.
    Rename { zone_id: String, known_name: String, new_name: String, unanswered: UnansweredSaves },
    Reshape {
        zone_id: String,
        known_polygon: Vec<Vec<f64>>,
        new_polygon: Vec<Vec<f64>>,
        unanswered: UnansweredSaves,
    },
}

/// What a plain "Save" must not do by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveOffer {
    SaveAsAnotherZone,
    CreateAgain,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ChangeProblem {
    /// Not sent, or refused by the server.
    NotSaved(String),
    /// Sent, and nobody knows whether it was carried out.
    NotAnswered(String),
    /// Not sent: an unanswered attempt to create this zone seems to have been carried out.
    AskFirst { reason: String, offer: SaveOffer },
    /// Someone else changed the same field. Nothing was sent.
    ChangedElsewhere { reason: String, stored: Box<ZoneSpec> },
}

impl ChangeProblem {
    pub fn reason(&self) -> &str {
        match self {
            Self::NotSaved(reason)
            | Self::NotAnswered(reason)
            | Self::AskFirst { reason, .. }
            | Self::ChangedElsewhere { reason, .. } => reason,
        }
    }
}

fn stored_zone(stored: &[ZoneSpec], zone_id: &str) -> Result<ZoneSpec, ChangeProblem> {
    stored.iter().find(|zone| zone.id == zone_id).cloned().ok_or_else(|| {
        ChangeProblem::NotSaved("Not saved. Someone else has deleted this zone meanwhile.".to_string())
    })
}

impl ZoneChange {
    pub fn unanswered(&self) -> &UnansweredSaves {
        match self {
            Self::Create { unanswered, .. } | Self::Rename { unanswered, .. } | Self::Reshape { unanswered, .. } => unanswered,
        }
    }

    /// The zone to send.
    pub fn applied_to(&self, stored: &[ZoneSpec]) -> Result<ZoneSpec, ChangeProblem> {
        match self {
            Self::Create { zone, unanswered } => {
                let is_own = |other: &&ZoneSpec| other.id == zone.id && unanswered.has_sent_exactly(other);
                if let Some(own) = stored.iter().find(is_own) {
                    return Ok(ZoneSpec { created_ns: own.created_ns, ..zone.clone() });
                }
                // Whatever ID is typed now: saving would make a second zone of the same drawing.
                if let Some(other) = stored.iter().find(|other| unanswered.has_sent_id(&other.id)) {
                    return Err(ChangeProblem::AskFirst {
                        reason: format!(
                            "Not saved again. A zone with the ID {} is stored now: “{}”. It may be the one you just \
                             saved. Look at it in the list of zones.",
                            other.id, other.name
                        ),
                        offer: SaveOffer::SaveAsAnotherZone,
                    });
                }
                if let Some(deleted) = &unanswered.seen_stored {
                    return Err(ChangeProblem::AskFirst {
                        reason: format!(
                            "Not saved again. The zone “{}” was stored, and has been deleted meanwhile. Create it \
                             again only if it is still needed.",
                            deleted.name
                        ),
                        offer: SaveOffer::CreateAgain,
                    });
                }
                match stored.iter().find(|other| is_same_zone_id(&zone.id, &other.id)) {
                    Some(other) => Err(ChangeProblem::NotSaved(format!(
                        "Not saved. The zone “{}” already has the ID {}. Choose another.",
                        other.name, other.id
                    ))),
                    None => Ok(zone.clone()),
                }
            }
            Self::Rename { zone_id, known_name, new_name, unanswered } => {
                let zone = stored_zone(stored, zone_id)?;
                let is_own = unanswered.sent.iter().any(|sent| sent.name == zone.name);
                if zone.name != *known_name && zone.name != *new_name && !is_own {
                    return Err(ChangeProblem::ChangedElsewhere {
                        reason: format!(
                            "Not saved. Someone else has renamed this zone to “{}”. Save again to use your name.",
                            zone.name
                        ),
                        stored: Box::new(zone),
                    });
                }
                Ok(ZoneSpec { name: new_name.clone(), ..zone })
            }
            Self::Reshape { zone_id, known_polygon, new_polygon, unanswered } => {
                let zone = stored_zone(stored, zone_id)?;
                let is_own = unanswered.sent.iter().any(|sent| sent.polygon_geo == zone.polygon_geo);
                if zone.polygon_geo != *known_polygon && zone.polygon_geo != *new_polygon && !is_own {
                    return Err(ChangeProblem::ChangedElsewhere {
                        reason: "Not saved. Someone else has changed this outline meanwhile. Save again to replace \
                                 theirs, or cancel to keep it."
                            .to_string(),
                        stored: Box::new(zone),
                    });
                }
                Ok(ZoneSpec { polygon_geo: new_polygon.clone(), ..zone })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored() -> Vec<ZoneSpec> {
        serde_json::from_str(include_str!("../../tests/ux/fixtures/zones.json")).unwrap()
    }

    fn rename(new_name: &str) -> ZoneChange {
        ZoneChange::Rename {
            zone_id: "zone-pond".to_string(),
            known_name: "Pond".to_string(),
            new_name: new_name.to_string(),
            unanswered: UnansweredSaves::default(),
        }
    }

    fn unanswered(sent: &[ZoneSpec]) -> UnansweredSaves {
        UnansweredSaves { sent: sent.to_vec(), seen_stored: None }
    }

    #[test]
    fn a_rename_keeps_what_others_changed_in_the_other_fields() {
        let mut stored = stored();
        stored[0].polygon_geo.pop();
        stored[0].properties = serde_json::json!({"note": "frogs"});
        let sent = rename("Lake").applied_to(&stored).unwrap();
        assert_eq!(sent, ZoneSpec { name: "Lake".to_string(), ..stored[0].clone() });
    }

    #[test]
    fn a_new_outline_keeps_the_newest_name() {
        let mut stored = stored();
        let known_polygon = stored[0].polygon_geo.clone();
        stored[0].name = "Lake".to_string();
        let new_polygon = known_polygon[1..].to_vec();
        let reshape = ZoneChange::Reshape {
            zone_id: "zone-pond".to_string(),
            known_polygon,
            new_polygon: new_polygon.clone(),
            unanswered: UnansweredSaves::default(),
        };
        let sent = reshape.applied_to(&stored).unwrap();
        assert_eq!((sent.name.as_str(), sent.polygon_geo), ("Lake", new_polygon));
        stored[0].polygon_geo[0][0] += 0.001;
        assert!(matches!(reshape.applied_to(&stored), Err(ChangeProblem::ChangedElsewhere { .. })));
    }

    #[test]
    fn the_same_field_changed_by_someone_else_is_not_overwritten_unseen() {
        let mut stored = stored();
        stored[0].name = "Lake".to_string();
        let problem = rename("Big pond").applied_to(&stored).unwrap_err();
        assert!(problem.reason().contains("“Lake”"), "{problem:?}");
        assert!(rename("Lake").applied_to(&stored).is_ok(), "both chose the same name");
    }

    #[test]
    fn a_deleted_zone_is_not_brought_back_and_a_new_one_replaces_none() {
        assert!(rename("Lake").applied_to(&[]).unwrap_err().reason().contains("deleted"));
        let mut twin = stored().remove(0);
        twin.id = "ZONE-Pond".to_string();
        assert!(create(&twin, &[]).applied_to(&stored()).unwrap_err().reason().contains("already"));
        twin.id = "zone-lake".to_string();
        assert_eq!(create(&twin, &[]).applied_to(&stored()), Ok(twin));
    }

    fn create(zone: &ZoneSpec, sent: &[ZoneSpec]) -> ZoneChange {
        ZoneChange::Create { zone: zone.clone(), unanswered: unanswered(sent) }
    }

    #[test]
    fn what_an_unanswered_attempt_stored_is_not_somebody_elses() {
        let mut stored = stored();
        let known = stored[0].clone();
        stored[0].name = "Lake".to_string();
        stored[0].polygon_geo[0][0] += 0.001;
        let sent = unanswered(&stored[..1]);
        let rename = ZoneChange::Rename {
            zone_id: known.id.clone(),
            known_name: known.name.clone(),
            new_name: "Mere".to_string(),
            unanswered: sent.clone(),
        };
        assert_eq!(rename.applied_to(&stored).unwrap().name, "Mere");
        let new_polygon = known.polygon_geo[1..].to_vec();
        let reshape = ZoneChange::Reshape {
            zone_id: known.id,
            known_polygon: known.polygon_geo,
            new_polygon: new_polygon.clone(),
            unanswered: sent,
        };
        assert_eq!(reshape.applied_to(&stored).unwrap().polygon_geo, new_polygon);
        stored[0].name = "Theirs".to_string();
        stored[0].polygon_geo[0][0] += 0.001;
        for change in [rename, reshape] {
            assert!(matches!(change.applied_to(&stored), Err(ChangeProblem::ChangedElsewhere { .. })));
        }
    }

    #[test]
    fn a_new_zone_that_was_stored_and_deleted_is_not_created_again_unasked() {
        let own = stored().remove(0);
        let sent = ZoneSpec { created_ns: None, ..own.clone() };
        let after = |seen_stored| ZoneChange::Create {
            zone: sent.clone(),
            unanswered: UnansweredSaves { sent: vec![sent.clone()], seen_stored },
        };
        let others = &stored()[1..];
        let problem = after(Some(own.clone())).applied_to(others).unwrap_err();
        assert!(matches!(problem, ChangeProblem::AskFirst { offer: SaveOffer::CreateAgain, .. }), "{problem:?}");
        assert!(problem.reason().contains("“Pond” was stored, and has been deleted"), "{problem:?}");
        assert_eq!(after(None).applied_to(others), Ok(sent.clone()));
        assert!(after(Some(own)).applied_to(&stored()).is_ok(), "still there");
    }

    #[test]
    fn a_zone_stored_although_its_answer_was_lost_is_the_own_one() {
        let stored = stored();
        let sent = ZoneSpec { created_ns: None, ..stored[0].clone() };
        assert_eq!(create(&sent, &[sent.clone()]).applied_to(&stored), Ok(stored[0].clone()));
        let renamed = ZoneSpec { name: "Lake".to_string(), ..sent.clone() };
        let again = create(&renamed, &[sent.clone(), renamed.clone()]).applied_to(&stored).unwrap();
        assert_eq!((again.name.as_str(), again.created_ns), ("Lake", stored[0].created_ns));
    }

    #[test]
    fn a_zone_with_the_id_of_an_unanswered_one_may_be_the_own_one_whatever_it_looks_like() {
        let sent = ZoneSpec { created_ns: None, ..stored().remove(0) };
        let other_id = ZoneSpec { id: "zone-lake".to_string(), ..sent.clone() };
        let mut reshaped = stored();
        reshaped[0].polygon_geo.pop();
        let mut renamed_and_reshaped = reshaped.clone();
        renamed_and_reshaped[0].name = "Theirs".to_string();
        let cases = [
            (&other_id, stored()),
            (&sent, reshaped),
            (&sent, renamed_and_reshaped.clone()),
            (&other_id, renamed_and_reshaped),
        ];
        for (zone, stored) in cases {
            let problem = create(zone, &[sent.clone()]).applied_to(&stored).unwrap_err();
            assert!(matches!(problem, ChangeProblem::AskFirst { offer: SaveOffer::SaveAsAnotherZone, .. }), "{problem:?}");
            let reason = problem.reason();
            assert!(reason.contains("zone-pond") && reason.contains(&stored[0].name), "{reason}");
            assert!(!reason.contains("Choose"), "{reason}");
        }
        // Not there: it was not carried out.
        assert_eq!(create(&other_id, &[sent.clone()]).applied_to(&stored()[1..]), Ok(other_id));
    }

    #[test]
    fn a_polygon_is_sent_back_digit_for_digit() {
        // As MapLibre gives them, with 16 and 17 digits.
        let polygon = "[[41.878113600000006,-87.62979819999998],[40.00012345678901,-88.00000000000001],[0.1,5e-324]]";
        let points: Vec<Vec<f64>> = serde_json::from_str(polygon).unwrap();
        assert_eq!(serde_json::to_string(&points).unwrap(), polygon);
        // Without the feature `float_roundtrip` serde_json reads this one digit off.
        let longitude = 9.007199254740993e-5;
        assert_eq!(serde_json::from_str::<f64>("9.007199254740993e-5").unwrap(), longitude);
    }
}
