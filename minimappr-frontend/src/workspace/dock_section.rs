//! One section of a dock: a heading with the section's state, a notice when its
//! feed fails, and a body that opens and closes.

use super::section_status::{unreadable_records_text, SectionStatus};
use crate::panels::live_clock::ticking_now_ms;
use crate::state::feed_health::FeedAvailability;
use crate::state::{AppState, PolledFeed};
use leptos::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeadingTone {
    #[default]
    Neutral,
    Warning,
    Danger,
}

impl HeadingTone {
    fn class(self) -> &'static str {
        match self {
            Self::Neutral => "workspace-drawer-badge",
            Self::Warning => "workspace-drawer-badge warn",
            Self::Danger => "workspace-drawer-badge danger",
        }
    }
}

/// What the heading says while the section has items.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SectionHeading {
    pub text: String,
    pub tone: HeadingTone,
    /// There are items, but none that asks for attention: start closed.
    pub starts_closed: bool,
}

/// The state of one feed's list, for a section or any other view of the feed.
pub fn section_status_memo(feed: Option<PolledFeed>, item_count: Signal<usize>) -> Memo<SectionStatus> {
    let availability = feed.map(|feed| use_context::<AppState>().expect("AppState").feed_health.availability(feed));
    Memo::new(move |_| {
        let availability = availability.map_or(FeedAvailability::Current, |availability| availability.get());
        SectionStatus::new(&availability, item_count.get())
    })
}

/// Why the data of a feed is missing or old; nothing while it is current.
#[component]
pub fn FeedNotice(feed: PolledFeed, status: Memo<SectionStatus>) -> impl IntoView {
    let health = use_context::<AppState>().expect("AppState").feed_health.of(feed);
    let has_notice = Memo::new(move |_| status.with(|status| status.notice_text(None).is_some()));
    move || {
        has_notice.get().then(|| {
            let now_ms = ticking_now_ms();
            let text = move || {
                status.with(|status| status.notice_text(health.with(|health| health.data_age_seconds(now_ms.get()))))
            };
            view! { <p class="feed-notice" role="note">{text}</p> }
        })
    }
}

/// How many records of the feed's last answer are missing in the list.
#[component]
pub fn UnreadableRecordsNotice(feed: PolledFeed) -> impl IntoView {
    let health = use_context::<AppState>().expect("AppState").feed_health.of(feed);
    let text = Memo::new(move |_| health.with(|health| unreadable_records_text(health.unreadable_record_count)));
    move || text.get().map(|text| view! { <p class="feed-notice" role="note">{text}</p> })
}

/// `open` is the reader's saved choice and applies while there is something to
/// show. An empty section starts closed; opening it then is not saved, and lasts
/// until it is closed: what the reader opened does not close by itself.
#[component]
pub fn DockSection(
    title: &'static str,
    icon: &'static str,
    open: RwSignal<bool>,
    /// Without one the section fills from live events only.
    #[prop(optional)]
    feed: Option<PolledFeed>,
    #[prop(into)] item_count: Signal<usize>,
    /// Default: the number of items.
    #[prop(optional, into)]
    heading: Option<Signal<SectionHeading>>,
    /// Stays visible while the body is closed.
    #[prop(optional, into)]
    summary: Option<ViewFn>,
    children: Children,
) -> impl IntoView {
    let status = section_status_memo(feed, item_count);
    let heading = Memo::new(move |_| match heading {
        Some(heading) => heading.get(),
        None => SectionHeading { text: item_count.get().to_string(), ..SectionHeading::default() },
    });
    let heading_text = move || {
        status
            .with(|status| status.heading_text(item_count.get()))
            .map(str::to_string)
            .unwrap_or_else(|| heading.with(|heading| heading.text.clone()))
    };
    let heading_class = move || match status.get() {
        SectionStatus::Failed { .. } => HeadingTone::Danger.class(),
        _ if item_count.get() == 0 => HeadingTone::Neutral.class(),
        _ => heading.with(|heading| heading.tone).class(),
    };

    let can_open = Memo::new(move |_| status.with(|status| status.may_show_body(item_count.get())));
    let starts_closed = Memo::new(move |_| item_count.get() == 0 || heading.with(|heading| heading.starts_closed));
    let opened_although_quiet = RwSignal::new(false);
    let is_open =
        Memo::new(move |_| can_open.get() && (opened_although_quiet.get() || (!starts_closed.get() && open.get())));
    let toggle = move |_| {
        if !can_open.get_untracked() {
            return;
        }
        let will_be_open = !is_open.get_untracked();
        if starts_closed.get_untracked() {
            opened_although_quiet.set(will_be_open);
        } else {
            opened_although_quiet.set(false);
            open.set(will_be_open);
        }
    };

    view! {
        <section class="workspace-drawer" class:workspace-drawer-collapsed=move || !is_open.get() aria-label=title>
            <h2 class="workspace-drawer-heading">
                <button
                    type="button"
                    class="workspace-drawer-header"
                    aria-expanded=move || is_open.get().to_string()
                    aria-disabled=move || (!can_open.get()).then_some("true")
                    on:click=toggle
                >
                    <span class="material-symbols-rounded workspace-drawer-icon" aria-hidden="true">{icon}</span>
                    <span class="workspace-drawer-title">{title}</span>
                    <span class=heading_class>{heading_text}</span>
                    <span class="material-symbols-rounded workspace-drawer-toggle" aria-hidden="true">
                        {move || if is_open.get() { "expand_less" } else { "expand_more" }}
                    </span>
                </button>
            </h2>
            {feed.map(|feed| view! { <FeedNotice feed status /> <UnreadableRecordsNotice feed /> })}
            {summary.map(|summary| view! {
                <Show when=move || { item_count.get() > 0 }>
                    <div class="workspace-drawer-summary">{summary.run()}</div>
                </Show>
            })}
            <div class="workspace-drawer-body">{children()}</div>
        </section>
    }
}
