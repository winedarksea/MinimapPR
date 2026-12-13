package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.sessionLabelClassifierModelId
import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.reportableSoundCategoryOfLabel

/** The V3 "Human" class (Mammalia): speech in the room, never put on the lock-screen notification. */
private const val HUMAN_SCIENTIFIC_NAME = "Homo sapiens"

/**
 * How the live screen groups a label: by the reportable sound category the
 * core assigns it (`reportable_sound_category_of_label`, the same table the
 * session reports by), so Live, the notification and the host agree.
 */
enum class FieldSoundCategory {
    BIRD,
    /** Drone and aircraft engines: their own list above the birds, and an alert. */
    DRONE,
    /** Gunshots, explosions, fireworks, sirens (experimental): their own list above the birds, and an alert. */
    GUNSHOT_EXPLOSION,
    /** Named, but in no reportable category (Human, Dog, frogs, a coyote): muted "Other sounds" group. */
    OTHER_SOUND,
    /** No name on this phone or from the host: listed with the birds, but never claimed as a bird in the notification. */
    UNKNOWN,
}

fun FieldSpeciesNameLookup.soundCategory(labelId: UInt?): FieldSoundCategory {
    val label = labelId?.let { labelFor(it.toInt()) } ?: return FieldSoundCategory.UNKNOWN
    val classifierModelId = sessionLabelClassifierModelId(labelId) ?: return FieldSoundCategory.UNKNOWN
    val reportable = try {
        reportableSoundCategoryOfLabel(classifierModelId, label.commonName, label.taxonGroup)
    } catch (unknownModel: FieldFfiException.InvalidArgument) {
        return FieldSoundCategory.UNKNOWN
    }
    return when (reportable) {
        FieldReportableSoundCategory.BIRDS -> FieldSoundCategory.BIRD
        FieldReportableSoundCategory.DRONE -> FieldSoundCategory.DRONE
        FieldReportableSoundCategory.GUNSHOT_EXPLOSION -> FieldSoundCategory.GUNSHOT_EXPLOSION
        null -> FieldSoundCategory.OTHER_SOUND
    }
}

/** The reportable category a Live category stands for; null for other and unnamed sounds. */
fun FieldSoundCategory.reportableSoundCategory(): FieldReportableSoundCategory? = when (this) {
    FieldSoundCategory.BIRD -> FieldReportableSoundCategory.BIRDS
    FieldSoundCategory.DRONE -> FieldReportableSoundCategory.DRONE
    FieldSoundCategory.GUNSHOT_EXPLOSION -> FieldReportableSoundCategory.GUNSHOT_EXPLOSION
    FieldSoundCategory.OTHER_SOUND, FieldSoundCategory.UNKNOWN -> null
}

fun FieldSpeciesNameLookup.isHumanVoice(labelId: UInt?): Boolean =
    labelId?.let { labelFor(it.toInt()) }?.scientificName == HUMAN_SCIENTIFIC_NAME
