package com.minimappr.field.ui.live

import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.min
import com.minimappr.field.ui.components.FieldCard
import com.minimappr.field.ui.components.FieldSectionHeader

/** A drawing helps only once it shows where a sound was; phones alone are an empty map. */
internal val LiveSceneModel.showsWhereASoundWas: Boolean get() = positions.isNotEmpty() || directions.isNotEmpty()

/**
 * One line about locating until a sound has a position or direction, then
 * the scene. Every scene frame is turned to this phone and its partner
 * ([LiveSceneFrameKind]), so it is always labelled as relative.
 */
@Composable
internal fun LiveLocationSection(model: LiveScreenModel, highlightedSoundKey: LiveSoundKey?, renderer: LiveSceneRenderer, maximumHeightFractionOfWindow: Float) {
    if (!model.scene.showsWhereASoundWas) {
        FieldCard(testTag = LiveScreenTestTags.LOCATION_PENDING) { StatusLine(model.statusLine) }
        return
    }
    FieldSectionHeader(title = LiveUserFacingText.RELATIVE_TO_PHONES, supportingText = LiveUserFacingText.RELATIVE_TO_PHONES_SUPPORTING)
    val windowHeight = with(LocalDensity.current) { LocalWindowInfo.current.containerSize.height.toDp() }
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val sceneHeight = min(maxWidth, windowHeight * maximumHeightFractionOfWindow)
        renderer.Scene(model.scene, highlightedSoundKey, Modifier.fillMaxWidth().height(sceneHeight))
    }
    if (model.sceneHints.isNotEmpty()) {
        Text(
            model.sceneHints.joinToString(" "),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.testTag(LiveScreenTestTags.SCENE_HINTS),
        )
    }
    StatusLine(model.statusLine)
}

@Composable
private fun StatusLine(text: String) = Text(text, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag(LiveScreenTestTags.STATUS_LINE))
