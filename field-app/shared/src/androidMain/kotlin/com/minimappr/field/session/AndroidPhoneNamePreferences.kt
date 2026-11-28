package com.minimappr.field.session

import android.content.Context
import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.chirplab.fieldPlatformName
import com.minimappr.field.settings.FieldLegacyPhoneNameSource
import com.minimappr.field.ui.displayPhoneModel

private const val PREFERENCES_FILE_NAME = "field_identity"
private const val PHONE_NAME_KEY = "phone_name"

/**
 * The user-set phone name (Home), kept in app preferences so Home and the
 * session runner read the same value. Unset reads as the tidied model name
 * ("Pixel 7a"); a deliberately cleared name stays blank, which the device
 * setup turns into "no display name" so the partner falls back to the model.
 *
 * Legacy: `FieldUserSettingsStore` (device.phoneName) supersedes this and
 * imports the saved value once through [FieldLegacyPhoneNameSource]. Home and
 * the session runner keep using [load]/[save] until integration moves them to
 * the store; after that only [savedPhoneNameOrNull] (the migration) remains.
 */
class AndroidPhoneNamePreferences(context: Context, private val configuration: FieldIdentityConfiguration) : FieldLegacyPhoneNameSource {
    private val preferences = context.applicationContext.getSharedPreferences(PREFERENCES_FILE_NAME, Context.MODE_PRIVATE)

    fun load(): String = savedPhoneNameOrNull() ?: defaultAndroidPhoneName()

    override fun savedPhoneNameOrNull(): String? = preferences.getString(PHONE_NAME_KEY, null)

    /** Caps and saves; returns what was saved so the field shows the capped text. */
    fun save(name: String): String {
        val capped = name.take(configuration.phoneNameMaximumCharacters)
        preferences.edit().putString(PHONE_NAME_KEY, capped).apply()
        return capped
    }
}

/** The unset-name default ("Pixel 7a"), shared with the settings store's defaults. */
fun defaultAndroidPhoneName(): String = displayPhoneModel(fieldPlatformName())
