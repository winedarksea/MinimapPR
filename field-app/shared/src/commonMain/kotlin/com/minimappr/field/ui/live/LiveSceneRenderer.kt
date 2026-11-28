package com.minimappr.field.ui.live

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier

/**
 * Draws a [LiveSceneModel]. The Live screen depends only on this, so a map
 * renderer (tiles under the same metres) can replace the Canvas one without
 * touching the model or the screen. Implementations size themselves within
 * [modifier] and tag their root with [LiveScreenTestTags.SCENE].
 */
interface LiveSceneRenderer {
    @Composable
    fun Scene(scene: LiveSceneModel, highlightedSoundKey: LiveSoundKey?, modifier: Modifier)
}
