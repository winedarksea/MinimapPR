package com.minimappr.field.ui.live

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.components.FieldCard

private const val NANOSECONDS_PER_SECOND = 1e9

/**
 * Where [headline]'s call was, from this call's own evidence: the drawn
 * position of the one bird it fed, else its own pair bearing, else the
 * phones that heard it. A bird's position is the bird's latest, so it counts
 * only when this call was strong enough to locate and the position is no
 * older than the call (within [positionMaximumLagSeconds]).
 */
internal fun FieldSessionPicture.headlineWhere(headline: LiveHeadlineCall, scene: LiveSceneModel, positionMaximumLagSeconds: Double): LiveSoundWhere =
    headlinePosition(headline, scene, positionMaximumLagSeconds)
        ?: headline.bearingText?.let { LiveSoundWhere.Direction(it, headline.bearingFitsEitherSide) }
        ?: LiveSoundWhere.HeardNearby(headline.heardBy)

private fun FieldSessionPicture.headlinePosition(headline: LiveHeadlineCall, scene: LiveSceneModel, maximumLagSeconds: Double): LiveSoundWhere? {
    val capturedNs = headline.captureSessionTimeNs ?: return null
    val call = calls.firstOrNull { it.callId == headline.callId && it.localizable } ?: return null
    val birdEntityId = call.birdEntityIds.singleOrNull() ?: return null
    val positionedNs = entities.firstOrNull { it.birdEntityId == birdEntityId }?.lastHeardSessionTimeNs ?: return null
    if ((capturedNs - positionedNs) / NANOSECONDS_PER_SECOND > maximumLagSeconds) return null
    return scene.positions.firstOrNull { it.shapeId.birdEntityId == birdEntityId }?.let(scene::wherePositioned)
}

/** Name, age and location in one sentence for a screen reader. */
internal fun spokenCall(name: String, age: String, where: String, unusualHere: Boolean): String =
    listOfNotNull(name, age, where, if (unusualHere) LiveUserFacingText.UNUSUAL_HERE else null).joinToString()

/** The newest named bird call, or that there is none yet. No score: that is in the species' detail. */
@Composable
internal fun LiveHeadlineCard(headline: LiveHeadlineCall?, where: LiveSoundWhere?, modifier: Modifier = Modifier) {
    if (headline == null || where == null) {
        FieldCard(modifier = modifier, testTag = LiveScreenTestTags.HEADLINE_EMPTY) { Text(LiveUserFacingText.NO_BIRD_NAMED_YET, style = MaterialTheme.typography.bodyLarge) }
        return
    }
    val spoken = spokenCall(headline.commonName, headline.timeText(), where.text(), headline.unusualHere)
    FieldCard(
        modifier = modifier.semantics(mergeDescendants = true) { contentDescription = spoken },
        testTag = LiveScreenTestTags.HEADLINE,
    ) {
        Text(headline.commonName, style = MaterialTheme.typography.headlineMedium)
        Text(headline.timeText(), style = MaterialTheme.typography.bodyLarge)
        Text(where.text(), style = MaterialTheme.typography.bodyLarge)
        if (headline.unusualHere) Text(LiveUserFacingText.UNUSUAL_HERE, style = MaterialTheme.typography.bodyMedium)
    }
}
