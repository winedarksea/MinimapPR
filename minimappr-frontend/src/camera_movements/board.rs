//! The state behind the strip, without a browser.

use crate::api::StopOutcome;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovementPhase {
    Running,
    /// No result came, so the camera may still turn.
    Unknown,
    /// Shown a moment longer; see `LINGER_MS`.
    Ended,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraMovement {
    /// One per movement, for `show` and `end`.
    pub key: String,
    pub camera_id: String,
    pub camera_name: String,
    /// What it does, without a full stop: "Point to where it was heard".
    pub text: String,
    pub phase: MovementPhase,
}

/// One press of Stop with its repeats.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StopPress {
    number: u32,
    camera_name: String,
    /// The movements it is for. A later one of the same camera is not stopped by it.
    movement_keys: Vec<String>,
    /// False once it is not repeated any more.
    is_repeating: bool,
    outcome: Option<StopOutcome>,
    problem: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopState {
    Sending,
    Confirmed,
    Superseded,
    Gone,
    NotConfirmed { reason: String, is_repeating: bool },
}

impl StopState {
    pub fn short_text(&self) -> &'static str {
        match self {
            Self::Sending => "Stopping…",
            Self::Confirmed => "Stopped",
            Self::Superseded => "Moves again",
            Self::Gone => "Removed",
            Self::NotConfirmed { is_repeating: true, .. } => "Not confirmed yet",
            Self::NotConfirmed { is_repeating: false, .. } => "Press again",
        }
    }

    pub fn text(&self) -> String {
        match self {
            Self::Sending => "Stopping…".to_string(),
            Self::Confirmed => "Stop confirmed.".to_string(),
            Self::Superseded => "A newer request moves the camera now. Press Stop to end that too.".to_string(),
            Self::Gone => "The camera is no longer there.".to_string(),
            Self::NotConfirmed { reason, is_repeating } => {
                let next = if *is_repeating { "Sending it again." } else { "Press Stop again." };
                format!("Stop not confirmed: {}. {next}", reason.trim_end_matches('.'))
            }
        }
    }
}

/// Why a requested move was not made, when the place where it was asked for is gone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub text: String,
    /// Then the camera may well move, and has to be stopped with the others.
    pub is_moved_by_another: bool,
}

/// One line of the strip.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CameraLine {
    pub camera_id: String,
    pub camera_name: String,
    pub movement_texts: Vec<String>,
    pub refusal: Option<Refusal>,
    pub stop: Option<StopState>,
}

impl CameraLine {
    /// Nothing says that this camera moves, so "Stop all" is not for it.
    pub fn has_only_a_refusal(&self) -> bool {
        self.refusal.as_ref().is_some_and(|refusal| !refusal.is_moved_by_another)
            && self.movement_texts.is_empty()
            && self.stop.is_none()
    }

    /// For the narrow buttons of a phone.
    pub fn short_text(&self) -> Option<&'static str> {
        self.stop.as_ref().map(StopState::short_text).or(self.refusal.as_ref().map(|_| "Not done"))
    }
}

#[derive(Clone, Debug, Default)]
pub struct MovementBoard {
    movements: Vec<CameraMovement>,
    stops: BTreeMap<String, StopPress>,
    /// Presses that were confirmed a moment ago, for a line that has nothing else to show it.
    confirmed_presses: BTreeMap<String, u32>,
    /// The last one of each camera, with its number.
    refusals: BTreeMap<String, (u32, Refusal)>,
}

impl MovementBoard {
    pub fn show(&mut self, movement: CameraMovement) {
        match self.movements.iter_mut().find(|shown| shown.key == movement.key) {
            Some(shown) => *shown = movement,
            None => self.movements.push(movement),
        }
    }

    /// The same movement under another key. A Stop pressed for it stays its Stop.
    pub fn take_over(&mut self, key: &str, movement: CameraMovement) {
        for press in self.stops.values_mut() {
            press.movement_keys.iter_mut().filter(|pressed| *pressed == key).for_each(|pressed| *pressed = movement.key.clone());
        }
        self.movements.retain(|shown| shown.key != key);
        self.show(movement);
    }

    /// True when it was shown and had not ended.
    pub fn end(&mut self, key: &str) -> bool {
        match self.movements.iter_mut().find(|shown| shown.key == key && shown.phase != MovementPhase::Ended) {
            Some(shown) => {
                shown.phase = MovementPhase::Ended;
                true
            }
            None => false,
        }
    }

    pub fn drop_ended(&mut self, key: &str) {
        self.movements.retain(|shown| shown.key != key || shown.phase != MovementPhase::Ended);
    }

    pub fn show_refusal(&mut self, number: u32, camera_id: &str, refusal: Refusal) {
        self.refusals.insert(camera_id.to_string(), (number, refusal));
    }

    /// With a number only that one, not a newer one.
    pub fn forget_refusal(&mut self, camera_id: &str, number: Option<u32>) {
        if number.is_none() || self.refusals.get(camera_id).map(|(shown, _)| *shown) == number {
            self.refusals.remove(camera_id);
        }
    }

    pub fn is_open(&self, key: &str) -> bool {
        self.movements.iter().any(|shown| shown.key == key && shown.phase != MovementPhase::Ended)
    }

    /// A new press replaces the one before it and takes over its movements.
    pub fn press_stop(&mut self, number: u32, camera_id: &str, camera_name: &str) {
        let movement_keys = self
            .movements
            .iter()
            .filter(|shown| shown.camera_id == camera_id && shown.phase != MovementPhase::Ended)
            .map(|shown| shown.key.clone())
            .collect();
        let press = StopPress {
            number,
            camera_name: camera_name.to_string(),
            movement_keys,
            is_repeating: true,
            outcome: None,
            problem: None,
        };
        self.stops.insert(camera_id.to_string(), press);
        self.confirmed_presses.remove(camera_id);
    }

    /// The end of a held move is a Stop too. It goes on with what an unconfirmed Stop was for;
    /// returns whether there was one.
    pub fn press_release(&mut self, number: u32, camera_id: &str, camera_name: &str) -> bool {
        let stopped_before = self.stops.get(camera_id).filter(|press| press.is_repeating).map(|press| press.movement_keys.clone());
        let was_stopping = stopped_before.is_some();
        self.press_stop(number, camera_id, camera_name);
        if let Some(press) = self.press(camera_id, number) {
            press.movement_keys = stopped_before.unwrap_or_default();
        }
        was_stopping
    }

    fn press(&mut self, camera_id: &str, number: u32) -> Option<&mut StopPress> {
        self.stops.get_mut(camera_id).filter(|press| press.number == number)
    }

    /// Returns the movements that are over by a Stop or a newer move: those of unknown outcome. A
    /// running one is ended by its own answer.
    pub fn stop_answered(&mut self, camera_id: &str, number: u32, answer: Result<StopOutcome, String>) -> Vec<String> {
        let Some(press) = self.press(camera_id, number) else { return Vec::new() };
        press.outcome = answer.as_ref().ok().copied();
        press.problem = answer.err();
        if press.outcome.is_none() {
            return Vec::new();
        }
        let keys = press.movement_keys.clone();
        let is_unknown = |key: &String| {
            self.movements.iter().any(|shown| shown.key == *key && shown.phase == MovementPhase::Unknown)
        };
        keys.into_iter().filter(is_unknown).collect()
    }

    pub fn needs_another_stop(&self, camera_id: &str, number: u32) -> bool {
        self.stops.get(camera_id).is_some_and(|press| {
            press.number == number
                && match press.outcome {
                    None => true,
                    Some(StopOutcome::Confirmed) => press.movement_keys.iter().any(|key| self.is_open(key)),
                    Some(StopOutcome::Superseded | StopOutcome::Gone) => false,
                }
        })
    }

    /// Without a confirmation the line stays, and says so; see also `forget_outcome`.
    pub fn end_stop(&mut self, camera_id: &str, number: u32) {
        let Some(press) = self.press(camera_id, number) else { return };
        press.is_repeating = false;
        if press.outcome == Some(StopOutcome::Confirmed) {
            self.stops.remove(camera_id);
            self.confirmed_presses.insert(camera_id.to_string(), number);
        }
    }

    /// Once a person could read it.
    pub fn forget_outcome(&mut self, camera_id: &str, number: u32) {
        if self.press(camera_id, number).is_some_and(|press| matches!(press.outcome, Some(StopOutcome::Superseded | StopOutcome::Gone))) {
            self.stops.remove(camera_id);
        }
        if self.confirmed_presses.get(camera_id) == Some(&number) {
            self.confirmed_presses.remove(camera_id);
        }
    }

    /// For a camera of which nothing else is known.
    pub fn stop_state_or_last_confirmed(&self, camera_id: &str) -> Option<StopState> {
        self.stop_state(camera_id).or_else(|| self.confirmed_presses.contains_key(camera_id).then_some(StopState::Confirmed))
    }

    /// While this is true a new movement of the camera would be stopped, or would undo the Stop.
    pub fn is_stopping(&self, camera_id: &str) -> bool {
        self.stops.get(camera_id).is_some_and(|press| press.is_repeating)
    }

    pub fn is_any_stopping(&self) -> bool {
        self.stops.values().any(|press| press.is_repeating)
    }

    /// Only for one that the server has accepted: until then the Stop goes on.
    pub fn give_way_to_held_move(&mut self, camera_id: &str) {
        self.stops.remove(camera_id);
    }

    pub fn stop_state(&self, camera_id: &str) -> Option<StopState> {
        self.stops.get(camera_id).map(|press| {
            match (press.outcome, press.problem.clone()) {
                (Some(StopOutcome::Confirmed), _) => StopState::Confirmed,
                (Some(StopOutcome::Superseded), _) => StopState::Superseded,
                (Some(StopOutcome::Gone), _) => StopState::Gone,
                (None, Some(reason)) => StopState::NotConfirmed { reason, is_repeating: press.is_repeating },
                (None, None) => StopState::Sending,
            }
        })
    }

    /// Cameras in a fixed order, so that no Stop button changes its place under the pointer.
    pub fn lines(&self) -> Vec<CameraLine> {
        let mut lines: BTreeMap<&str, CameraLine> = BTreeMap::new();
        for movement in &self.movements {
            let line = lines.entry(&movement.camera_id).or_insert_with(|| CameraLine {
                camera_id: movement.camera_id.clone(),
                camera_name: movement.camera_name.clone(),
                ..Default::default()
            });
            let text = match movement.phase {
                MovementPhase::Running => format!("Running: {}", movement.text),
                MovementPhase::Unknown => format!("Outcome unknown, it may still turn: {}", movement.text),
                MovementPhase::Ended => format!("Ended: {}", movement.text),
            };
            // The alert and the camera's status can both tell of one Follow.
            if !line.movement_texts.contains(&text) {
                line.movement_texts.push(text);
            }
        }
        for (camera_id, (_, refusal)) in &self.refusals {
            let line = lines.entry(camera_id).or_insert_with(|| CameraLine {
                camera_id: camera_id.clone(),
                camera_name: camera_id.clone(),
                ..Default::default()
            });
            line.refusal = Some(refusal.clone());
        }
        for (camera_id, press) in &self.stops {
            let stop = self.stop_state(camera_id);
            match lines.get_mut(camera_id.as_str()) {
                Some(line) => line.stop = stop,
                // Pressed in the camera panel: a Stop that works needs no strip.
                None if matches!(stop, Some(StopState::NotConfirmed { .. } | StopState::Superseded | StopState::Gone)) => {
                    let line = CameraLine {
                        camera_id: camera_id.clone(),
                        camera_name: press.camera_name.clone(),
                        stop,
                        ..Default::default()
                    };
                    lines.insert(camera_id, line);
                }
                None => {}
            }
        }
        lines.into_values().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn movement(key: &str, camera_id: &str, phase: MovementPhase) -> CameraMovement {
        CameraMovement { key: key.into(), camera_id: camera_id.into(), camera_name: camera_id.into(), text: key.into(), phase }
    }

    fn board(movements: &[(&str, &str, MovementPhase)]) -> MovementBoard {
        let mut board = MovementBoard::default();
        for (key, camera_id, phase) in movements {
            board.show(movement(key, camera_id, *phase));
        }
        board
    }

    #[test]
    fn each_camera_has_one_line_whatever_it_does() {
        use MovementPhase::{Running, Unknown};
        let board = board(&[("a", "cam-2", Unknown), ("b", "cam-1", Running), ("c", "cam-2", Running)]);
        let lines = board.lines();
        assert_eq!(lines.iter().map(|line| line.camera_id.as_str()).collect::<Vec<_>>(), ["cam-1", "cam-2"]);
        assert_eq!(lines[1].movement_texts.len(), 2);
    }

    #[test]
    fn a_stop_is_repeated_until_confirmed_and_its_movements_ended() {
        let mut board = board(&[("a", "cam", MovementPhase::Running)]);
        board.press_stop(1, "cam", "cam");
        assert!(board.stop_answered("cam", 1, Ok(StopOutcome::Confirmed)).is_empty(), "a running one waits for its own answer");
        assert!(board.needs_another_stop("cam", 1), "the Stop may have overtaken the movement");
        // Started after the press: not its business.
        board.show(movement("later", "cam", MovementPhase::Running));
        board.end("a");
        assert!(!board.needs_another_stop("cam", 1));
        board.end_stop("cam", 1);
        assert!(!board.is_stopping("cam"));
        assert!(board.is_open("later"));
    }

    #[test]
    fn a_stop_stays_with_a_movement_that_gets_another_key() {
        let mut board = board(&[("request", "cam", MovementPhase::Running)]);
        board.press_stop(1, "cam", "cam");
        board.stop_answered("cam", 1, Ok(StopOutcome::Confirmed));
        board.take_over("request", movement("row", "cam", MovementPhase::Running));
        assert!(!board.is_open("request"));
        assert!(board.needs_another_stop("cam", 1), "it may have overtaken the request");
        board.end("row");
        assert!(!board.needs_another_stop("cam", 1));
    }

    #[test]
    fn a_stop_that_a_newer_move_superseded_is_over_and_says_so_for_a_moment() {
        let mut board = board(&[("own", "cam", MovementPhase::Running), ("lost", "cam", MovementPhase::Unknown)]);
        board.press_stop(1, "cam", "Barn");
        assert_eq!(board.stop_answered("cam", 1, Ok(StopOutcome::Superseded)), ["lost"]);
        assert!(!board.needs_another_stop("cam", 1), "it would end the newer move");
        board.end_stop("cam", 1);
        assert!(!board.is_stopping("cam"));
        assert_eq!(board.stop_state("cam"), Some(StopState::Superseded));
        board.press_stop(2, "cam", "Barn");
        board.forget_outcome("cam", 1);
        assert_eq!(board.stop_state("cam"), Some(StopState::Sending), "a new press is a new Stop");
        board.stop_answered("cam", 2, Ok(StopOutcome::Superseded));
        board.end_stop("cam", 2);
        board.forget_outcome("cam", 2);
        assert_eq!(board.stop_state("cam"), None);
    }

    #[test]
    fn a_stop_for_a_camera_that_is_gone_ends_everything_at_once() {
        let mut board = board(&[("lost", "cam", MovementPhase::Unknown)]);
        board.press_stop(1, "cam", "Barn");
        assert_eq!(board.stop_answered("cam", 1, Ok(StopOutcome::Gone)), ["lost"]);
        assert!(!board.needs_another_stop("cam", 1));
        board.end_stop("cam", 1);
        board.end("lost");
        board.drop_ended("lost");
        assert_eq!(board.lines()[0].stop, Some(StopState::Gone));
        board.forget_outcome("cam", 1);
        assert!(board.lines().is_empty());
    }

    #[test]
    fn a_confirmed_press_can_be_shown_for_a_moment_and_a_newer_one_replaces_it() {
        let mut board = board(&[]);
        let press = |board: &mut MovementBoard, number| {
            board.press_stop(number, "cam", "cam");
            board.stop_answered("cam", number, Ok(StopOutcome::Confirmed));
            board.end_stop("cam", number);
        };
        press(&mut board, 1);
        assert_eq!(board.stop_state("cam"), None, "over for everything else");
        assert_eq!(board.stop_state_or_last_confirmed("cam"), Some(StopState::Confirmed));
        press(&mut board, 2);
        board.forget_outcome("cam", 1);
        assert_eq!(board.stop_state_or_last_confirmed("cam"), Some(StopState::Confirmed));
        board.press_stop(3, "cam", "cam");
        assert_eq!(board.stop_state_or_last_confirmed("cam"), Some(StopState::Sending));
        board.forget_outcome("cam", 2);
        board.stop_answered("cam", 3, Err("x".into()));
        board.end_stop("cam", 3);
        assert!(matches!(board.stop_state_or_last_confirmed("cam"), Some(StopState::NotConfirmed { .. })));
    }

    #[test]
    fn a_refusal_has_a_line_until_its_time_is_over_or_a_newer_one_comes() {
        let refusal = |text: &str| Refusal { text: text.into(), is_moved_by_another: false };
        let mut board = board(&[("a", "cam", MovementPhase::Ended)]);
        board.show_refusal(1, "cam", refusal("Not done: x."));
        assert_eq!(board.lines().len(), 1);
        assert_eq!(board.lines()[0].short_text(), Some("Not done"));
        assert!(!board.lines()[0].has_only_a_refusal(), "its movement still lingers");
        board.show_refusal(2, "cam", refusal("Not done: y."));
        board.forget_refusal("cam", Some(1));
        board.drop_ended("a");
        assert_eq!(board.lines()[0].refusal, Some(refusal("Not done: y.")));
        assert!(board.lines()[0].has_only_a_refusal());
        board.show_refusal(2, "cam", Refusal { is_moved_by_another: true, ..refusal("Held.") });
        assert!(!board.lines()[0].has_only_a_refusal(), "somebody else moves it");
        board.forget_refusal("cam", Some(2));
        assert!(board.lines().is_empty());
        board.show_refusal(3, "cam", refusal("Not done: z."));
        board.forget_refusal("cam", None);
        assert!(board.lines().is_empty(), "a new request replaces it");
    }

    #[test]
    fn one_movement_known_from_two_sides_is_one_text() {
        let mut board = board(&[("row", "cam", MovementPhase::Running)]);
        board.show(CameraMovement { key: "status".into(), ..movement("row", "cam", MovementPhase::Running) });
        assert_eq!(board.lines()[0].movement_texts, ["Running: row"]);
    }

    #[test]
    fn an_unknown_movement_ends_with_a_confirmed_stop_only() {
        let mut board = board(&[("a", "cam", MovementPhase::Unknown)]);
        board.press_stop(1, "cam", "cam");
        assert!(board.stop_answered("cam", 1, Err("Unreachable.".into())).is_empty());
        assert_eq!(board.stop_state("cam").unwrap().text(), "Stop not confirmed: Unreachable. Sending it again.");
        assert!(board.needs_another_stop("cam", 1));
        assert_eq!(board.stop_answered("cam", 1, Ok(StopOutcome::Confirmed)), ["a"]);
        assert_eq!(board.stop_state("cam"), Some(StopState::Confirmed));
    }

    #[test]
    fn letting_go_of_a_button_takes_over_an_unconfirmed_stop() {
        let mut board = board(&[("a", "cam", MovementPhase::Unknown)]);
        assert!(!board.press_release(1, "cam", "cam"));
        assert!(board.stop_answered("cam", 1, Ok(StopOutcome::Confirmed)).is_empty(), "it was only for the held move");
        board.press_stop(2, "cam", "cam");
        assert!(board.press_release(3, "cam", "cam"));
        assert_eq!(board.stop_answered("cam", 3, Ok(StopOutcome::Confirmed)), ["a"]);
    }

    #[test]
    fn a_further_press_replaces_the_first_and_an_unconfirmed_one_stays_visible() {
        let mut board = board(&[]);
        board.press_stop(1, "cam", "cam");
        assert!(board.lines().is_empty(), "the camera panel shows its own state");
        board.press_stop(2, "cam", "cam");
        assert!(!board.needs_another_stop("cam", 1));
        board.stop_answered("cam", 1, Ok(StopOutcome::Confirmed));
        assert_eq!(board.stop_state("cam"), Some(StopState::Sending));
        board.stop_answered("cam", 2, Err("x".into()));
        board.end_stop("cam", 2);
        assert!(!board.is_stopping("cam"));
        assert_eq!(board.lines()[0].stop.as_ref().unwrap().text(), "Stop not confirmed: x. Press Stop again.");
    }
}
