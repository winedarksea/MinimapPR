package com.minimappr.field.classify

import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.decodeSessionLabelId

/**
 * Label-space-aware names for session label ids (`(space << 24) | row`):
 * BirdNET rows through the V3 CSV, YAMNet rows through its class map, drone
 * head rows through its metadata labels. Implements the existing
 * [FieldSpeciesNameLookup] so the Live screen, notification and
 * SESSION_PICTURE resolve every space without changes. Non-BirdNET labels
 * carry a non-`Aves` [BirdnetV3Label.taxonGroup], which is what puts them
 * under "Other sounds" in `ui/live/LiveSoundCategory`.
 */
class FieldSessionLabelNameLookup(
    private val birdnetNames: FieldSpeciesNameLookup,
    private val yamnetClassMap: YamnetClassMap?,
    private val droneHeadLabels: FieldEmbeddingHeadLabels?,
) : FieldSpeciesNameLookup {
    override fun labelFor(labelId: Int): BirdnetV3Label? {
        val decoded = try {
            decodeSessionLabelId(labelId.toUInt())
        } catch (unknownSpace: FieldFfiException.InvalidArgument) {
            return null
        }
        val row = decoded.row.toInt()
        return when (decoded.classifierModelId) {
            FieldClassifierModelIds.BIRDNET -> birdnetNames.labelFor(row)
            FieldClassifierModelIds.YAMNET -> yamnetClassMap?.takeIf { row < it.size }?.let { yamnetLabel(it[row]) }
            FieldClassifierModelIds.DRONE_HEAD -> droneHeadLabels?.labels?.getOrNull(row)?.let(::droneHeadLabel)
            else -> null
        }
    }

    companion object {
        /** `taxonGroup` for YAMNet AudioSet classes (generic sound events, birds included: BirdNET names species). */
        const val YAMNET_TAXON_GROUP = "AudioSet sound event"

        /** `taxonGroup` for drone-head labels. */
        const val DRONE_HEAD_TAXON_GROUP = "Drone head"

        private const val YAMNET_LABEL_ID_PREFIX = "yamnet:"
        private const val DRONE_HEAD_LABEL_ID_PREFIX = "drone_head:"

        fun yamnetLabel(yamnetClass: YamnetClass) = BirdnetV3Label(
            birdnetId = YAMNET_LABEL_ID_PREFIX + yamnetClass.audioSetMid,
            scientificName = yamnetClass.audioSetMid,
            commonName = yamnetClass.displayName,
            taxonGroup = YAMNET_TAXON_GROUP,
        )

        fun droneHeadLabel(label: String) = BirdnetV3Label(
            birdnetId = DRONE_HEAD_LABEL_ID_PREFIX + label,
            scientificName = label,
            // Metadata labels are lowercase ids ("drone", "coyote"); show them capitalised.
            commonName = label.replaceFirstChar { it.uppercaseChar() },
            taxonGroup = DRONE_HEAD_TAXON_GROUP,
        )
    }
}

/** Which model a session label id came from; null for an id outside every known space. */
fun sessionLabelClassifierModelId(labelId: UInt): UShort? = try {
    decodeSessionLabelId(labelId).classifierModelId
} catch (unknownSpace: FieldFfiException.InvalidArgument) {
    null
}
