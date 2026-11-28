package com.minimappr.field.settings

import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals

class FieldLegacyPhoneNameMigrationTest {
    @Test
    fun legacySavedPhoneNameIsImportedOnFirstOpen() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile(), FakeFieldLegacyPhoneNameSource("Kitchen"))
        assertEquals("Kitchen", opened.store.settings.value.device.phoneName)
        opened.close()
    }

    @Test
    fun deliberatelyBlankLegacyNameStaysBlank() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile(), FakeFieldLegacyPhoneNameSource(""))
        assertEquals("", opened.store.settings.value.device.phoneName)
        opened.close()
    }

    @Test
    fun noLegacyNameKeepsTheModelNameDefault() = runBlocking {
        val opened = OpenFieldUserSettingsStore.open(temporaryFieldUserSettingsFile(), FakeFieldLegacyPhoneNameSource(null))
        assertEquals(TEST_DEFAULT_PHONE_NAME, opened.store.settings.value.device.phoneName)
        opened.close()
    }

    @Test
    fun afterMigrationTheStoreIsTheSourceOfTruth() = runBlocking {
        val settingsFile = temporaryFieldUserSettingsFile()
        val legacy = FakeFieldLegacyPhoneNameSource("Kitchen")
        val first = OpenFieldUserSettingsStore.open(settingsFile, legacy)
        // Back to the default name: the codec drops the key, which must not re-trigger the import.
        first.store.updateDevicePreferences { it.copy(phoneName = TEST_DEFAULT_PHONE_NAME) }
        first.store.settings.first { it.device.phoneName == TEST_DEFAULT_PHONE_NAME }
        first.close()

        legacy.savedPhoneName = "Stale legacy edit"
        val reopened = OpenFieldUserSettingsStore.open(settingsFile, legacy)
        assertEquals(TEST_DEFAULT_PHONE_NAME, reopened.store.settings.value.device.phoneName)
        reopened.close()
    }

    @Test
    fun legacyNameSavedAfterAnUnmigratedStartIsPickedUpLater() = runBlocking {
        val settingsFile = temporaryFieldUserSettingsFile()
        val legacy = FakeFieldLegacyPhoneNameSource(null)
        OpenFieldUserSettingsStore.open(settingsFile, legacy).close()

        legacy.savedPhoneName = "Porch"
        val reopened = OpenFieldUserSettingsStore.open(settingsFile, legacy)
        assertEquals("Porch", reopened.store.settings.value.device.phoneName)
        reopened.close()
    }
}
