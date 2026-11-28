package com.minimappr.field.ui

import com.minimappr.field.models.FieldModelMemberIds

/**
 * How the UI names a chain member's model in banners and chips. YAMNet and
 * the drone head share one noun: users switch them as one "drone detection".
 */
object FieldChainMemberNouns {
    val byMemberId: Map<String, String> = mapOf(
        FieldModelMemberIds.BIRDNET to "Bird model",
        FieldModelMemberIds.YAMNET to "Drone detection model",
        FieldModelMemberIds.DRONE_HEAD to "Drone detection model",
    )

    /** A member the registry adds later is named by its id until it gets a noun here. */
    fun nounFor(memberId: String): String = byMemberId[memberId] ?: "Model $memberId"
}
