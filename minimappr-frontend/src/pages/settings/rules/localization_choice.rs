//! How well a sound must be placed for a rule to alert, stored as the rule's `reporting_modalities`.

use crate::api::RuleModel;
use leptos::prelude::*;

/// Also matches a bearing without a range, so it is the "direction or position" choice.
const LOCALIZED_MODALITY: &str = "localized";
const POSITION_ONLY_MODALITY: &str = "position_only";
const NOT_LOCALIZED_MODALITY: &str = "omni";
const POSITION_ONLY_NOTE: &str =
    "Rarely fires on a site with one node: a single node usually gives only a direction.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalizationChoice {
    Any,
    DirectionOrPosition,
    PositionOnly,
    NotLocalizedOnly,
    /// A saved list the other choices cannot express. Kept until another one is picked.
    AsSaved,
}

impl LocalizationChoice {
    fn from_modalities(modalities: &[String]) -> Self {
        match modalities {
            [] => Self::Any,
            [only] if only == LOCALIZED_MODALITY => Self::DirectionOrPosition,
            [only] if only == POSITION_ONLY_MODALITY => Self::PositionOnly,
            [only] if only == NOT_LOCALIZED_MODALITY => Self::NotLocalizedOnly,
            _ => Self::AsSaved,
        }
    }

    fn option_value(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::DirectionOrPosition => "direction_or_position",
            Self::PositionOnly => "position_only",
            Self::NotLocalizedOnly => "not_localized_only",
            Self::AsSaved => "as_saved",
        }
    }

    /// The list to store for a picked option, or None to leave the saved one alone.
    fn modalities_for_option(value: &str) -> Option<Vec<String>> {
        if value == Self::Any.option_value() {
            Some(Vec::new())
        } else if value == Self::DirectionOrPosition.option_value() {
            Some(vec![LOCALIZED_MODALITY.to_string()])
        } else if value == Self::PositionOnly.option_value() {
            Some(vec![POSITION_ONLY_MODALITY.to_string()])
        } else if value == Self::NotLocalizedOnly.option_value() {
            Some(vec![NOT_LOCALIZED_MODALITY.to_string()])
        } else {
            None
        }
    }
}

#[component]
pub fn LocalizationChoiceField(rules: RwSignal<Vec<RuleModel>>, index: usize) -> impl IntoView {
    let modalities = move || {
        rules.with(|items| {
            items
                .get(index)
                .map(|rule| rule.when.reporting_modalities.clone())
                .unwrap_or_default()
        })
    };
    let option = move |choice: LocalizationChoice, label: String| {
        view! {
            <option
                value=choice.option_value()
                selected=move || LocalizationChoice::from_modalities(&modalities()) == choice
            >
                {label}
            </option>
        }
    };

    view! {
        <label>"Localization"
            <select
                class="settings-field-input"
                on:change=move |event| {
                    let picked = LocalizationChoice::modalities_for_option(&event_target_value(&event));
                    if let Some(modalities) = picked {
                        rules.update(|items| {
                            if let Some(rule) = items.get_mut(index) {
                                rule.when.reporting_modalities = modalities;
                            }
                        });
                    }
                }
            >
                {option(LocalizationChoice::Any, "Any".to_string())}
                {option(LocalizationChoice::DirectionOrPosition, "Direction or position".to_string())}
                {option(LocalizationChoice::PositionOnly, "Position only".to_string())}
                {option(LocalizationChoice::NotLocalizedOnly, "Only when not localized".to_string())}
                {move || {
                    let saved = modalities();
                    (LocalizationChoice::from_modalities(&saved) == LocalizationChoice::AsSaved)
                        .then(|| option(LocalizationChoice::AsSaved, format!("As saved: {}", saved.join(", "))))
                }}
            </select>
            {move || {
                (LocalizationChoice::from_modalities(&modalities()) == LocalizationChoice::PositionOnly)
                    .then(|| view! { <small class="muted">{POSITION_ONLY_NOTE}</small> })
            }}
        </label>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(values: &[&str]) -> Vec<String> {
        values.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn each_choice_stores_a_list_that_reads_back_as_itself() {
        for (choice, stored) in [
            (LocalizationChoice::Any, list(&[])),
            (
                LocalizationChoice::DirectionOrPosition,
                list(&["localized"]),
            ),
            (LocalizationChoice::PositionOnly, list(&["position_only"])),
            (LocalizationChoice::NotLocalizedOnly, list(&["omni"])),
        ] {
            let modalities = LocalizationChoice::modalities_for_option(choice.option_value());
            assert_eq!(modalities, Some(stored.clone()));
            assert_eq!(LocalizationChoice::from_modalities(&stored), choice);
        }
    }

    #[test]
    fn lists_the_choices_cannot_express_are_left_as_saved() {
        for saved in [list(&["localized", "omni"]), list(&["bearing_only"])] {
            let choice = LocalizationChoice::from_modalities(&saved);
            assert_eq!(choice, LocalizationChoice::AsSaved);
            assert_eq!(
                LocalizationChoice::modalities_for_option(choice.option_value()),
                None
            );
        }
    }
}
