package com.minimappr.field.session

import com.minimappr.field.classify.FieldClassificationWindowPcmProvider
import com.minimappr.field.ffi.FieldClassificationWindow
import com.minimappr.field.ffi.FieldRescoreFailure

/**
 * Where [FieldSessionController] sends on-duty classification windows. The
 * platform-neutral controller cannot own a thread, so the jvmCommon
 * `FieldSessionClassifierBridge` implements this with the one-thread worker.
 */
interface FieldClassificationWindowSink {
    /**
     * Called on the capture thread. Must not block: drop the window if busy.
     * [pcmProvider] returns the window as one chain member's model takes it
     * (`classificationWindowPcmLeF32ForModel(first, count, classifierModelId)`:
     * 3 → 32 kHz raw, 4 → 16 kHz conditioned); call it only for an accepted
     * window and only off the capture thread (it copies, resamples and
     * decodes 3 s of audio). It may throw (window evicted, session closed).
     * [offDutyClassifierModelIds]: models a clump partner covers on this
     * window (`FieldClassifierChainPlan.membersOnDuty`); empty without a rota.
     */
    fun offerClassificationWindow(
        window: FieldClassificationWindow,
        offDutyClassifierModelIds: Set<UShort> = emptySet(),
        pcmProvider: FieldClassificationWindowPcmProvider,
    )

    /**
     * Called on the capture or tick thread. Must not block: answer [onResult]
     * with `Busy` when the rescore queue is full. [onResult] runs once, on
     * the classifier thread (or here for an immediate refusal). A sink
     * without a classifier cannot score: it says so.
     */
    fun offerRescore(request: FieldSourceRescoreRequest, onResult: (FieldSourceRescoreResult) -> Unit) {
        onResult(FieldSourceRescoreResult.Failed(FieldRescoreFailure.MODEL_UNAVAILABLE))
    }
}
