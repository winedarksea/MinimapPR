package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.SessionEntryFailure
import com.minimappr.field.session.entry.SessionEntryPermission
import com.minimappr.field.session.entry.SessionEntryPreparationStep
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class SessionEntryProgressTextTest {
    @Test
    fun everyPreparationStepHasItsOwnWords() {
        val texts = SessionEntryPreparationStep.entries.map { it.progressText() }
        assertEquals(texts.size, texts.toSet().size)
    }

    @Test
    fun retryIsOfferedOnlyWhenTheSameRequestCanSucceed() {
        assertTrue(SessionEntryFailure.NoHostFound.retryingSameRequestCanHelp)
        assertTrue(SessionEntryFailure.RelayUnreachable("timeout").retryingSameRequestCanHelp)
        assertFalse(SessionEntryFailure.WrongJoinCode(remainingAttempts = 3).retryingSameRequestCanHelp)
        assertFalse(SessionEntryFailure.JoinCodeExhausted.retryingSameRequestCanHelp)
        assertFalse(SessionEntryFailure.NeedsAppUpdate.retryingSameRequestCanHelp)
        assertFalse(SessionEntryFailure.PermissionDenied(SessionEntryPermission.MICROPHONE).retryingSameRequestCanHelp)
    }
}
