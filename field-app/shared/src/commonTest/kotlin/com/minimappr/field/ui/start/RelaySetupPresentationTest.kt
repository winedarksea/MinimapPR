package com.minimappr.field.ui.start

import com.minimappr.field.session.entry.HostingBlocker
import com.minimappr.field.session.entry.HostingReadiness
import com.minimappr.field.ui.settings.FieldSettingsUserFacingText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RelaySetupPresentationTest {
    private val address = "https://relay.example.org"
    private fun blocked(vararg blockers: HostingBlocker) = HostingReadiness.Blocked(blockers.toList())

    @Test
    fun withoutAnAddressTheCodeCannotBeUsedWhateverTheNetworkSays() {
        for (readiness in listOf(HostingReadiness.Ready, blocked(HostingBlocker.RELAY_CHECK_IN_PROGRESS), blocked(HostingBlocker.NO_INTERNET_CONNECTION))) {
            assertEquals(CellularJoinAvailability.NeedsRelayAddress, cellularJoinAvailability(null, readiness))
        }
    }

    @Test
    fun aNewAddressCountsBeforeTheReadinessCheckHasSeenIt() {
        assertEquals(CellularJoinAvailability.Available, cellularJoinAvailability(address, blocked(HostingBlocker.RELAY_NOT_CONFIGURED)))
        assertEquals(CellularJoinAvailability.Available, cellularJoinAvailability(address, blocked(HostingBlocker.RELAY_CHECK_IN_PROGRESS)))
    }

    @Test
    fun aSilentRelaySuggestsCheckingTheAddressAndNoInternetDoesNot() {
        val silent = assertIs<CellularJoinAvailability.Doubtful>(cellularJoinAvailability(address, blocked(HostingBlocker.RELAY_UNREACHABLE)))
        assertTrue(silent.relayAddressMayBeWrong)
        val offline = assertIs<CellularJoinAvailability.Doubtful>(cellularJoinAvailability(address, blocked(HostingBlocker.NO_INTERNET_CONNECTION)))
        assertFalse(offline.relayAddressMayBeWrong)
    }

    @Test
    fun relayAddressesNeedASchemeAndAHost() {
        assertNull(relayAddressProblem(" https://relay.example.org/ "))
        assertNull(relayAddressProblem("http://192.168.1.30:8787"))
        for (wrong in listOf("", "relay.example.org", "ftp://relay", "https://", "https:///", "https://my relay")) assertNotNull(relayAddressProblem(wrong), wrong)
    }

    @Test
    fun settingsDoNotPromiseABuiltInRelay() {
        assertFalse(FieldSettingsUserFacingText.RELAY_ADDRESS_PLACEHOLDER.contains("built-in", ignoreCase = true))
        assertTrue(FieldSettingsUserFacingText.RELAY_ADDRESS_SUPPORTING.contains("no built-in relay"))
    }
}
