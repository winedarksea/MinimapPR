//! The host's call solves (onset clustering + LM, ~0.7 s for six clips) run
//! on one dedicated thread, not under the device lock that
//! `push_capture_block` takes, and not on the shell's tick or transport
//! thread. The device hands each `HostAction::SolveCall` job over under the
//! lock (a channel send), and collects outcomes on its next tick.
//!
//! The thread owns the localizer: `OnsetClipSetLocalizer` caches the last
//! aligned window in a `RefCell`, so it is `Send` but not shared. A settings
//! change sends the new localizer down the same channel, so jobs already
//! queued finish on the localizer they were planned with.
//!
//! Lifetime: the thread ends when the worker is dropped (queued jobs are
//! skipped, the job channel closes) and the drop joins it, waiting only for
//! an in-flight solve.
//!
//! Every accepted job yields exactly one outcome, so no call waits forever
//! in the host's solving state: a solve that panics is caught on the
//! thread; a job the thread can no longer take is failed at once; and the
//! submit side keeps a receipt (the job without its audio) of every job not
//! yet returned, so if the thread dies anyway, each is failed on the next
//! `take_finished`.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use minimappr_core::mesh::call_pipeline::ClipSetLocalizer;
use minimappr_core::mesh::call_solve::{solve_call, CallSolveJob, CallSolveOutcome};

use crate::error::FieldFfiError;

pub(crate) type BoxedClipSetLocalizer = Box<dyn ClipSetLocalizer + Send>;

const SOLVE_WORKER_THREAD_NAME: &str = "minimappr-call-solve";
const WORKER_STOPPED_REASON: &str = "call solve worker stopped";

enum SolveWorkerMessage {
    Solve(CallSolveJob),
    ReplaceLocalizer(BoxedClipSetLocalizer),
}

pub(crate) struct CallSolveWorker {
    jobs: Option<Sender<SolveWorkerMessage>>,
    outcomes: Receiver<CallSolveOutcome>,
    /// Outcomes of jobs the thread could not take, returned with the rest.
    refused: Vec<CallSolveOutcome>,
    /// Receipts of jobs sent and not yet returned, by call id.
    in_flight: BTreeMap<u64, CallSolveJob>,
    /// Set on drop: queued jobs are skipped, only an in-flight solve is waited for.
    stopping: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_owned())
}

fn run_worker(mut localizer: BoxedClipSetLocalizer, jobs: Receiver<SolveWorkerMessage>, outcomes: Sender<CallSolveOutcome>, stopping: Arc<AtomicBool>) {
    for message in jobs {
        if stopping.load(Ordering::Acquire) {
            return;
        }
        let job = match message {
            SolveWorkerMessage::ReplaceLocalizer(replacement) => {
                let previous = std::mem::replace(&mut localizer, replacement);
                // The new localizer is in place either way; a panicking
                // drop of the old one must not stop later solves.
                let _ = catch_unwind(AssertUnwindSafe(move || drop(previous)));
                continue;
            }
            SolveWorkerMessage::Solve(job) => job,
        };
        let outcome = match catch_unwind(AssertUnwindSafe(|| solve_call(&job, localizer.as_ref()))) {
            Ok(result) => CallSolveOutcome { job, result },
            Err(payload) => CallSolveOutcome::failed(job, format!("call solve panicked: {}", panic_message(payload.as_ref()))),
        };
        // The device is gone: nobody is left to apply the outcome.
        if outcomes.send(outcome).is_err() {
            return;
        }
    }
}

impl CallSolveWorker {
    pub(crate) fn spawn(localizer: BoxedClipSetLocalizer) -> Result<Self, FieldFfiError> {
        let (job_sender, job_receiver) = channel();
        let (outcome_sender, outcome_receiver) = channel();
        let stopping = Arc::new(AtomicBool::new(false));
        let worker_stopping = Arc::clone(&stopping);
        let thread = std::thread::Builder::new()
            .name(SOLVE_WORKER_THREAD_NAME.to_owned())
            .spawn(move || run_worker(localizer, job_receiver, outcome_sender, worker_stopping))
            .map_err(|error| FieldFfiError::InvalidArgument { detail: format!("could not start the call solve thread: {error}") })?;
        Ok(Self {
            jobs: Some(job_sender),
            outcomes: outcome_receiver,
            refused: Vec::new(),
            in_flight: BTreeMap::new(),
            stopping,
            thread: Some(thread),
        })
    }

    pub(crate) fn submit(&mut self, job: CallSolveJob) {
        let Some(jobs) = &self.jobs else {
            self.refused.push(CallSolveOutcome::failed(job, WORKER_STOPPED_REASON.to_owned()));
            return;
        };
        let receipt = job.receipt();
        match jobs.send(SolveWorkerMessage::Solve(job)) {
            Ok(()) => {
                self.in_flight.insert(receipt.call_id(), receipt);
            }
            Err(_) => self.refused.push(CallSolveOutcome::failed(receipt, WORKER_STOPPED_REASON.to_owned())),
        }
    }

    /// Jobs queued before this keep the previous localizer.
    pub(crate) fn replace_localizer(&mut self, localizer: BoxedClipSetLocalizer) {
        if let Some(jobs) = &self.jobs {
            // A stopped worker refuses every later job visibly (`submit`).
            let _ = jobs.send(SolveWorkerMessage::ReplaceLocalizer(localizer));
        }
    }

    /// Every outcome ready now, without waiting. If the thread has died,
    /// every job it had not returned comes back failed, and later jobs are
    /// refused.
    pub(crate) fn take_finished(&mut self) -> Vec<CallSolveOutcome> {
        // Checked before draining: whatever the thread sent before it ended
        // is in the channel by then.
        let thread_ended = self.thread.as_ref().is_some_and(|thread| thread.is_finished());
        let mut finished = std::mem::take(&mut self.refused);
        for outcome in self.outcomes.try_iter() {
            self.in_flight.remove(&outcome.job.call_id());
            finished.push(outcome);
        }
        if thread_ended {
            self.jobs = None;
            let lost = std::mem::take(&mut self.in_flight);
            finished.extend(lost.into_values().map(|receipt| CallSolveOutcome::failed(receipt, WORKER_STOPPED_REASON.to_owned())));
        }
        finished
    }
}

impl Drop for CallSolveWorker {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            // run_worker catches solve panics; a join error means the thread
            // died outside a solve, and there is no caller left to tell.
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
#[path = "mesh_device_solve_worker_tests.rs"]
mod tests;
