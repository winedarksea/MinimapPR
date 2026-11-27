package com.minimappr.field.session

import android.content.Context
import com.minimappr.field.FieldIdentityConfiguration
import com.minimappr.field.chirplab.fieldPlatformName
import com.minimappr.field.ui.displayPhoneModel

private const val PREFERENCES_FILE_NAME = "field_identity"
private const val PHONE_NAME_KEY = "phone_name"

/**
 * The user-set phone name (Home), kept in app preferences so Home and the
 * session runner read the same value. Unset reads as the tidied model name
 * ("Pixel 7a"); a deliberately cleared name stays blank, which the device
 * setup turns into "no display name" so the partner falls back to the model.
 */
class AndroidPhoneNamePreferences(context: Context, private val configuration: FieldIdentityConfiguration) {
    private val preferences = context.applicationContext.getSharedPreferences(PREFERENCES_FILE_NAME, Context.MODE_PRIVATE)

    fun load(): String = preferences.getString(PHONE_NAME_KEY, null) ?: displayPhoneModel(fieldPlatformName())

    /** Caps and saves; returns what was saved so the field shows the capped text. */
    fun save(name: String): String {
        val capped = name.take(configuration.phoneNameMaximumCharacters)
        preferences.edit().putString(PHONE_NAME_KEY, capped).apply()
        return capped
    }
}
