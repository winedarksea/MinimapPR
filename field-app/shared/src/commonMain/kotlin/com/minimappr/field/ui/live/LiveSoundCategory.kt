package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldSpeciesNameLookup

/** V3 labels CSV `taxon_group` for birds; everything else (Mammalia, Anthropogenic, Music, ...) is "other". */
private const val BIRD_TAXON_GROUP = "Aves"

/** The V3 "Human" class (Mammalia): speech in the room, never put on the lock-screen notification. */
private const val HUMAN_SCIENTIFIC_NAME = "Homo sapiens"

/** How the live screen groups a label. Display only: what reaches the FFI is unchanged. */
enum class FieldSoundCategory {
    BIRD,
    /** Known non-bird class (Human, Dog, Engine, frogs, insects, ...): muted "Other sounds" group. */
    OTHER_SOUND,
    /** No labels CSV (or id out of range): listed with the birds, but never claimed as a bird in the notification. */
    UNKNOWN,
}

fun FieldSpeciesNameLookup.soundCategory(labelId: UInt?): FieldSoundCategory {
    val label = labelId?.let { labelFor(it.toInt()) } ?: return FieldSoundCategory.UNKNOWN
    return if (label.taxonGroup == BIRD_TAXON_GROUP) FieldSoundCategory.BIRD else FieldSoundCategory.OTHER_SOUND
}

fun FieldSpeciesNameLookup.isHumanVoice(labelId: UInt?): Boolean =
    labelId?.let { labelFor(it.toInt()) }?.scientificName == HUMAN_SCIENTIFIC_NAME
