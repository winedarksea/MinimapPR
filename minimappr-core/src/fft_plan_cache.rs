//! Shared, lockable FFT plan cache for types that are `&self`-only, `Clone`
//! and `Sync` (so they cannot hold a `&mut FftPlanner`).
//!
//! `FftPlanner` caches plans by length internally; building a new planner per
//! call re-derives every twiddle table (and re-picks the SIMD algorithm) on
//! every call. The lock is held only while looking a plan up, never while a
//! transform runs. Clones share the cache.

use std::sync::{Arc, Mutex};

use rustfft::{Fft, FftNum, FftPlanner};

pub struct FftPlanCache<T: FftNum> {
    planner: Arc<Mutex<FftPlanner<T>>>,
}

impl<T: FftNum> FftPlanCache<T> {
    pub fn new() -> Self {
        Self {
            planner: Arc::new(Mutex::new(FftPlanner::new())),
        }
    }

    pub fn plan_forward(&self, length: usize) -> Arc<dyn Fft<T>> {
        self.lock_planner().plan_fft_forward(length)
    }

    pub fn plan_inverse(&self, length: usize) -> Arc<dyn Fft<T>> {
        self.lock_planner().plan_fft_inverse(length)
    }

    fn lock_planner(&self) -> std::sync::MutexGuard<'_, FftPlanner<T>> {
        // A panic while planning leaves the planner's plan map intact (it only
        // inserts finished plans), so a poisoned lock is still usable.
        self.planner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl<T: FftNum> Default for FftPlanCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: FftNum> Clone for FftPlanCache<T> {
    fn clone(&self) -> Self {
        Self {
            planner: Arc::clone(&self.planner),
        }
    }
}

impl<T: FftNum> std::fmt::Debug for FftPlanCache<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("FftPlanCache")
    }
}
