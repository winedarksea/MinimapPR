package com.minimappr.field.session.entry

import kotlin.test.Test
import kotlin.test.assertEquals

class AbandonedPermissionWaitTest {
    private val waiting = SessionEntryState.Preparing(SessionEntryPreparationStep.REQUESTING_PERMISSIONS)

    @Test
    fun aPermissionWaitNobodyOwnsIsOver() {
        assertEquals(SessionEntryState.Idle, waiting.withoutAbandonedPermissionWait(aStartIsWaiting = false))
    }

    @Test
    fun aRestoredWaitAndARunningPreparationStay() {
        assertEquals(waiting, waiting.withoutAbandonedPermissionWait(aStartIsWaiting = true))
        val connecting = SessionEntryState.Preparing(SessionEntryPreparationStep.CONNECTING_TO_HOST, SessionTransportKind.LOCAL_WIFI)
        val failed = SessionEntryState.Failed(SessionEntryFailure.NoHostFound)
        for (state in listOf(connecting, failed, SessionEntryState.Idle)) {
            assertEquals(state, state.withoutAbandonedPermissionWait(aStartIsWaiting = false))
        }
    }
}
