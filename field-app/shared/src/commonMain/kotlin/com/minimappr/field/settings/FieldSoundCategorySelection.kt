package com.minimappr.field.settings

import com.minimappr.field.ffi.FieldReportableSoundCategory

/**
 * Stable names for the reportable sound categories (preferences and the
 * `sound_categories` launch extra), independent of FFI enum renames.
 */
object FieldSoundCategoryWireNames {
    private const val BIRDS = "birds"
    private const val DRONE = "drone"
    private const val GUNSHOT_EXPLOSION = "gunshot_explosion"
    private const val SEPARATOR = ","

    fun name(category: FieldReportableSoundCategory): String = when (category) {
        FieldReportableSoundCategory.BIRDS -> BIRDS
        FieldReportableSoundCategory.DRONE -> DRONE
        FieldReportableSoundCategory.GUNSHOT_EXPLOSION -> GUNSHOT_EXPLOSION
    }

    fun category(name: String): FieldReportableSoundCategory? = FieldReportableSoundCategory.entries.firstOrNull { name(it) == name.trim().lowercase() }

    fun joined(categories: Collection<FieldReportableSoundCategory>): String = orderedSoundCategories(categories).joinToString(SEPARATOR) { name(it) }

    /** Null when any token is unknown (a newer build's category): the caller decides how loudly to fail. */
    fun parse(joined: String): List<FieldReportableSoundCategory>? {
        val tokens = joined.split(SEPARATOR).map { it.trim() }.filter { it.isNotEmpty() }
        val categories = tokens.map { category(it) ?: return null }
        return orderedSoundCategories(categories)
    }
}

/** Distinct, in the FFI enum's order (Birds first), so equal selections compare and store equal. */
fun orderedSoundCategories(categories: Collection<FieldReportableSoundCategory>): List<FieldReportableSoundCategory> =
    FieldReportableSoundCategory.entries.filter { it in categories }

/** A fresh install reports birds only, as every build before categories did. */
val DEFAULT_REPORTABLE_SOUND_CATEGORIES: List<FieldReportableSoundCategory> = listOf(FieldReportableSoundCategory.BIRDS)
