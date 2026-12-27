//! Tells the server's camera control which requests come from the same open page.

pub const PAGE_HEADER: &str = "X-Minimappr-Page";

thread_local! {
    // Not `randomUUID`: browsers have it only on HTTPS, and most sites are on plain HTTP.
    static PAGE_ID: String = format!("{:.0}-{:.0}", js_sys::Date::now(), js_sys::Math::random() * 1e9);
}

/// The same until the page is loaded again.
pub fn page_id() -> String {
    PAGE_ID.with(String::clone)
}
