package com.minimappr.field.settings

import androidx.datastore.preferences.core.mutablePreferencesOf
import androidx.datastore.preferences.core.stringPreferencesKey
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.session.SessionLaunchRole
import com.minimappr.field.session.effectiveClassifierChainJson
import com.minimappr.field.session.enabledClassifierMemberIds
import com.minimappr.field.session.sessionLaunchParametersFromSettings
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** Settings saved before sound categories keep doing what their chain did. */
class FieldSoundCategoryMigrationTest {
    private val codec = FieldUserSettingsPreferencesCodec(testFieldUserSettingsDefaults())
    private val chainKey = stringPreferencesKey("session_classifier_chain_json")
    private val categoriesKey = stringPreferencesKey("session_reportable_sound_categories")

    private val droneOnlyChain = defaultFieldPhoneClassifierChainJson()
        .let { setChainMemberEnabled(it, FieldModelMemberIds.BIRDNET, false) }
        .let { setChainMemberEnabled(it, FieldModelMemberIds.YAMNET, true) }
        .let { setChainMemberEnabled(it, FieldModelMemberIds.DRONE_HEAD, true) }

    @Test
    fun aDroneOnlyChainSavedBeforeCategoriesStaysDroneOnly() {
        val settings = codec.decode(mutablePreferencesOf(chainKey to droneOnlyChain))
        assertEquals(listOf(FieldReportableSoundCategory.DRONE), settings.session.reportableSoundCategories, "gunshots are never inferred")
        val launch = sessionLaunchParametersFromSettings(settings, SessionLaunchRole.HOST, "run")
        assertEquals(listOf(FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), enabledClassifierMemberIds(launch.effectiveClassifierChainJson()))
    }

    @Test
    fun aChainRunningNothingInfersBirdsAndAStoredSelectionWins() {
        val nothingOn = setChainMemberEnabled(defaultFieldPhoneClassifierChainJson(), FieldModelMemberIds.BIRDNET, false)
        assertEquals(listOf(FieldReportableSoundCategory.BIRDS), codec.decode(mutablePreferencesOf(chainKey to nothingOn)).session.reportableSoundCategories)
        val stored = codec.decode(mutablePreferencesOf(chainKey to droneOnlyChain, categoriesKey to "birds,drone"))
        assertEquals(listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE), stored.session.reportableSoundCategories)
    }

    @Test
    fun aSelectionTheChainAlreadyImpliesIsNotStoredAndRoundTrips() {
        val droneOnly = codec.decode(mutablePreferencesOf(chainKey to droneOnlyChain))
        val written = mutablePreferencesOf()
        codec.encode(droneOnly, written)
        assertNull(written[categoriesKey])
        assertEquals(droneOnly, codec.decode(written))

        val droneAndGunshots = droneOnly.copy(
            session = droneOnly.session.copy(
                reportableSoundCategories = listOf(FieldReportableSoundCategory.DRONE, FieldReportableSoundCategory.GUNSHOT_EXPLOSION),
            ),
        )
        codec.encode(droneAndGunshots, written)
        assertEquals("drone,gunshot_explosion", written[categoriesKey])
        assertEquals(droneAndGunshots, codec.decode(written))
    }
}
