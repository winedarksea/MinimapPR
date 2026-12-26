//! A request that ends when its answer is no longer wanted, so that the server
//! can stop counting and answer the next one.

use futures::future::{abortable, AbortHandle};
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::future::Future;

/// At most one request runs. Another one, or leaving the page, aborts it.
#[derive(Clone, Copy)]
pub struct CurrentRequest(StoredValue<Option<AbortHandle>>);

impl CurrentRequest {
    /// Belongs to the component that calls it.
    pub fn new() -> Self {
        let current = Self(StoredValue::new(None));
        on_cleanup(move || current.abort());
        current
    }

    /// `request` sends and stores the answer. After an abort none of its rest runs.
    pub fn replace_with(self, request: impl Future<Output = ()> + 'static) {
        self.abort();
        let (request, abort) = abortable(request);
        self.0.set_value(Some(abort));
        spawn_local(async move {
            let _ = request.await; // `Err`: aborted, so nobody waits for it.
        });
    }

    pub fn abort(self) {
        if let Some(abort) = self.0.try_update_value(Option::take).flatten() {
            abort.abort();
        }
    }
}
