package com.minimappr.field.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test

/** Runs in both unit test variants, so [BuildConfig] is the real one of each build type. */
class ExternalLaunchGateTest {
    private val logged = mutableListOf<String>()
    private var parses = 0
    private val secret = "join-code-K7QX"

    private fun admit(gate: ExternalLaunchGate, extras: String?) = gate.admit(extras) { parses++; "request for $it" }

    @Test
    fun aReleaseBuildIgnoresExtrasUnreadAndLogsOneLineWithoutThem() {
        assertNull(admit(ExternalLaunchGate(accepts = false, logLine = logged::add), secret))
        assertEquals(0, parses)
        assertEquals(1, logged.size)
        assertFalse(logged.single().contains(secret))
    }

    @Test
    fun aDebugBuildPassesExtrasOn() {
        assertEquals("request for $secret", admit(ExternalLaunchGate(accepts = true, logLine = logged::add), secret))
        assertEquals(emptyList<String>(), logged)
    }

    @Test
    fun aPlainLaunchIsSilentInBoth() {
        for (accepts in listOf(true, false)) assertNull(admit(ExternalLaunchGate(accepts, logged::add), null))
        assertEquals(emptyList<String>(), logged)
        assertEquals(0, parses)
    }

    @Test
    fun theBuildTypeDecidesByDefault() {
        val isDebugBuild = BuildConfig.BUILD_TYPE == "debug"
        assertEquals(isDebugBuild, admit(ExternalLaunchGate(logLine = logged::add), secret) != null)
    }
}
