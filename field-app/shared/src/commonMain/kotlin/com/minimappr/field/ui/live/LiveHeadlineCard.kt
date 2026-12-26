package com.minimappr.field.ui.live

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.components.FieldCard

/**
 * Where [headline]'s call was, from this call's own evidence: the drawn
 * position of the one bird it fed if this very call determined it, else its
 * own pair bearing, else the phones that heard it.
 */
internal fun FieldSessionPicture.headlineWhere(headline: LiveHeadlineCall, scene: LiveSceneModel): LiveSoundWhere =
    positionOfItsOneBird(headline, scene)?.takeIf { it.placement.callId == headline.callId }?.let(scene::wherePositioned)
        ?: headline.bearingText?.let { LiveSoundWhere.Direction(it, headline.bearingFitsEitherSide) }
        ?: LiveSoundWhere.HeardNearby(headline.heardBy)

/** Where an earlier call placed the headline's bird; null unless that call is known to be the earlier one. */
internal fun FieldSessionPicture.headlineLastPlaced(headline: LiveHeadlineCall, scene: LiveSceneModel): LiveSoundLocation? {
    val located = positionOfItsOneBird(headline, scene)?.takeIf { it.placement.callId != headline.callId } ?: return null
    val placedAgeSeconds = located.placement.ageSeconds ?: return null
    if (placedAgeSeconds <= (headline.ageSeconds ?: return null)) return null
    return scene.wherePositioned(located)?.let { placedLocation(located.shapeId, it, located.placement) }
}

/** Null when the call fed several birds: which one was heard is not known. */
private fun FieldSessionPicture.positionOfItsOneBird(headline: LiveHeadlineCall, scene: LiveSceneModel): LiveScenePosition? {
    val birdEntityId = calls.firstOrNull { it.callId == headline.callId }?.birdEntityIds?.singleOrNull() ?: return null
    return scene.positions.firstOrNull { it.shapeId.birdEntityId == birdEntityId }
}

/** Name, age and location in one sentence for a screen reader. */
internal fun spokenCall(name: String, age: String, where: String, unusualHere: Boolean): String =
    listOfNotNull(name, age, where, if (unusualHere) LiveUserFacingText.UNUSUAL_HERE else null).joinToString()

/** The newest named bird call, or that there is none yet. No score: that is in the species' detail. */
@Composable
internal fun LiveHeadlineCard(headline: LiveHeadlineCall?, where: LiveSoundWhere?, lastPlaced: LiveSoundLocation?, modifier: Modifier = Modifier) {
    if (headline == null || where == null) {
        FieldCard(modifier = modifier, testTag = LiveScreenTestTags.HEADLINE_EMPTY) { Text(LiveUserFacingText.NO_BIRD_NAMED_YET, style = MaterialTheme.typography.bodyLarge) }
        return
    }
    val spoken = spokenCall(headline.commonName, headline.timeText(), listOfNotNull(where.text(), lastPlaced?.text()).joinToString(), headline.unusualHere)
    FieldCard(
        modifier = modifier.semantics(mergeDescendants = true) { contentDescription = spoken },
        testTag = LiveScreenTestTags.HEADLINE,
    ) {
        Text(headline.commonName, style = MaterialTheme.typography.headlineMedium)
        Text(headline.timeText(), style = MaterialTheme.typography.bodyLarge)
        Text(where.text(), style = MaterialTheme.typography.bodyLarge)
        lastPlaced?.let { Text(it.text(), style = MaterialTheme.typography.bodyMedium) }
        if (headline.unusualHere) Text(LiveUserFacingText.UNUSUAL_HERE, style = MaterialTheme.typography.bodyMedium)
    }
}
