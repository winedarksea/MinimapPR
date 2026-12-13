package com.minimappr.field.settings

import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.classifierModelIdsForSoundCategories
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain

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

/**
 * Categories a chain saved before categories existed could express: its
 * two switches were "Bird species" (BirdNET) and "Drone detection" (YAMNet
 * + drone head). YAMNet alone never meant gunshots, so the experimental
 * category is never inferred.
 */
private val CATEGORIES_INFERRED_FROM_A_SAVED_CHAIN =
    listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE)

/**
 * The selection for settings stored without one (saved before categories):
 * the categories whose models the saved chain fully runs, else the default.
 * A drone-only user stays drone-only instead of being switched to BirdNET.
 * An unreadable chain infers the default; Settings reports the chain itself.
 */
fun soundCategoriesInferredFromChain(chainJson: String): List<FieldReportableSoundCategory> {
    val runningModelIds = try {
        parseFieldPhoneClassifierChain(chainJson).members.filter { it.enabled }.map { it.classifierModelId }.toSet()
    } catch (unreadable: FieldFfiException) {
        return DEFAULT_REPORTABLE_SOUND_CATEGORIES
    }
    val covered = CATEGORIES_INFERRED_FROM_A_SAVED_CHAIN.filter { category ->
        runningModelIds.containsAll(classifierModelIdsForSoundCategories(listOf(category)))
    }
    return covered.ifEmpty { DEFAULT_REPORTABLE_SOUND_CATEGORIES }
}
