@file:OptIn(ExperimentalTestApi::class)

package com.minimappr.field.ui.live

import androidx.compose.ui.geometry.Size
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.SkikoComposeUiTest
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.runSkikoComposeUiTest
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.unit.Density
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.node.FieldCaptureServiceState
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.session.entry.HostJoinCodeDisplay
import com.minimappr.field.session.entry.SessionEntryState
import com.minimappr.field.transport.FieldLanTransportCounters
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.syncStatus
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import kotlin.math.PI
import kotlin.test.assertTrue

/** Whole-screen states for the Live screen's off-device UI tests. */
internal object LiveScreenUiFixtures {
    const val JOIN_CODE_TEXT = "K7QX-731904"
    private const val CODE_EXPIRES_AT_UNIX_MS = 4_102_444_800_000L

    val hostingWifi = SessionEntryState.HostingWifi(listOf("192.168.1.20:47480"), memberCount = 1)
    val hostingCellular = SessionEntryState.HostingCellular(HostJoinCodeDisplay(JOIN_CODE_TEXT, CODE_EXPIRES_AT_UNIX_MS, 0, 5), memberCount = 1, relayConnected = true)

    private val robinCall = call(1u, 90 * SECOND_NS, 0.92f, listOf(selfId, partnerId))
    private val wrenCall = call(2u, 95 * SECOND_NS, 0.61f, listOf(partnerId), label = wrenId)

    /** Two phones, a wren heard after a robin; nothing has a direction. */
    val heardOnly = picture(emptyList(), emptyList(), listOf(robinCall, wrenCall))

    /** [heardOnly] where wrens are rare: its 0.61 is uncertain. */
    val uncertainWrenAfterARobin get() = session(heardOnly).copy(regional = LiveTestPictures.regionWhereWrensAreRare)
    val uncertainWrenOnly get() = session(heardOnly.copy(calls = listOf(wrenCall))).copy(regional = LiveTestPictures.regionWhereWrensAreRare)

    /** The newest call, a robin's, has a bearing from the pair: either side of their line. */
    val pairBearing = picture(
        listOf(bearing(40 * PI / 180, partnerId, 97 * SECOND_NS, callId = 3u, birdEntityId = null)),
        emptyList(),
        listOf(wrenCall, call(3u, 97 * SECOND_NS, 0.88f, listOf(selfId, partnerId), bearingCallId = 3u)),
        partnerDisplayName = "Sam's phone",
    )

    /** Three phones and a located robin, which is also the newest call. */
    val located = picture(
        emptyList(),
        emptyList(),
        listOf(wrenCall, call(4u, 98 * SECOND_NS, 0.9f, listOf(selfId, partnerId, thirdId), birdEntityIds = listOf(5u))),
        nodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 10.0, 0.0), node(thirdId, false, 5.0, 8.0, displayName = "Pixel 3a")),
        entities = listOf(entity(5u, 3.0, 4.0, relativeSigmaM = 1.0, lastHeardS = 98.0, lastHeardSessionNs = 98 * SECOND_NS, positionCallId = 4u)),
    )

    /** The same robin, placed at 40 s and heard again at 98 s by one phone, which cannot place it. */
    val placedEarlier = located.copy(
        calls = listOf(
            call(3u, 40 * SECOND_NS, 0.9f, listOf(selfId, partnerId, thirdId), birdEntityIds = listOf(5u)),
            call(4u, 98 * SECOND_NS, 0.7f, listOf(partnerId), birdEntityIds = listOf(5u)),
        ),
        entities = listOf(
            entity(5u, 3.0, 4.0, relativeSigmaM = 1.0, lastHeardS = 98.0, lastHeardSessionNs = 98 * SECOND_NS, positionCallId = 3u, positionSessionNs = 40 * SECOND_NS),
        ),
    )

    /** Three phones within a few steps of each other and a robin among them; a wren far off, at the edge of the scene. */
    val crowded = picture(
        emptyList(),
        emptyList(),
        listOf(
            call(3u, 90 * SECOND_NS, 0.8f, listOf(selfId, partnerId, thirdId), label = wrenId, birdEntityIds = listOf(6u)),
            call(4u, 98 * SECOND_NS, 0.9f, listOf(selfId, partnerId, thirdId), birdEntityIds = listOf(5u)),
        ),
        nodes = listOf(node(selfId, true, 0.0, 0.0), node(partnerId, false, 1.5, 0.0), node(thirdId, false, 0.7, 1.2, displayName = "Pixel 3a")),
        entities = listOf(
            entity(5u, 0.7, 0.4, relativeSigmaM = 0.4, lastHeardS = 98.0, lastHeardSessionNs = 98 * SECOND_NS, positionCallId = 4u),
            entity(6u, 14.0, 9.0, label = wrenId, relativeSigmaM = 1.5, lastHeardS = 90.0, lastHeardSessionNs = 90 * SECOND_NS, positionCallId = 3u),
        ),
    )

    /** The oldest of [longList]'s sounds, so its last row. */
    const val OLDEST_LABEL_ID = 100u

    /** Eleven unnamed sounds under a robin: a list much longer than the screen. */
    val longList = picture(
        emptyList(), emptyList(),
        (0u until 11u).map { call(100uL + it, (50L + it.toLong()) * SECOND_NS, 0.7f, listOf(selfId), label = OLDEST_LABEL_ID + it) } + robinCall,
    )

    fun session(picture: FieldSessionPicture, connectedPeerCount: Int = 1, isHost: Boolean = true) = FieldServiceStatus(
        serviceState = FieldCaptureServiceState.RUNNING,
        mode = FieldServiceMode.SESSION,
        session = FieldSessionStatus(
            sync = syncStatus(), transport = FieldLanTransportCounters(connectedPeerCount = connectedPeerCount), isHost = isHost,
            picture = picture, callCaptureTimesNs = picture.callCaptureTimesNs(),
        ),
        speciesNames = LiveTestPictures.names,
    )

    fun solo(picture: FieldSessionPicture) = session(picture, connectedPeerCount = 0).copy(mode = FieldServiceMode.CAPTURE)

    val soloPicture = picture(
        emptyList(), emptyList(), listOf(call(1u, 90 * SECOND_NS, 0.92f, listOf(selfId)), call(2u, 95 * SECOND_NS, 0.61f, listOf(selfId), label = wrenId)),
        nodes = listOf(node(selfId, true, null)),
    )
}

private const val SMALL_PHONE_WIDTH_DP = 360
private const val SMALL_PHONE_HEIGHT_DP = 740
private const val PIXELS_PER_DP = 2f

/** A 360 × 740 dp window at [fontScale], or the same phone held sideways. */
internal fun runSmallPhoneUiTest(fontScale: Float = 1f, landscape: Boolean = false, block: SkikoComposeUiTest.() -> Unit) = runSkikoComposeUiTest(
    size = Size(SMALL_PHONE_WIDTH_DP * PIXELS_PER_DP, SMALL_PHONE_HEIGHT_DP * PIXELS_PER_DP).let { if (landscape) Size(it.height, it.width) else it },
    density = Density(PIXELS_PER_DP, fontScale),
    block = block,
)

/**
 * Measured from the drawn lines: `hasVisualOverflow` compares the box with the
 * width the paragraph was offered, so it reports every wrapped-to-fit text.
 */
private fun TextLayoutResult.isWhollyInsideItsBox(): Boolean {
    val roundingPx = 1f
    return !didOverflowHeight && (0 until lineCount).none { line ->
        isLineEllipsized(line) || getLineRight(line) - getLineLeft(line) > size.width + roundingPx
    }
}

private fun ComposeUiTest.textLayouts(): List<TextLayoutResult> {
    val withText = SemanticsMatcher("has a text layout") { SemanticsActions.GetTextLayoutResult in it.config }
    return onAllNodes(withText, useUnmergedTree = true).fetchSemanticsNodes().flatMap { node ->
        mutableListOf<TextLayoutResult>().also { node.config[SemanticsActions.GetTextLayoutResult].action?.invoke(it) }
    }
}

/** "Microphon|e needed" for every line that ends inside a word. */
internal fun ComposeUiTest.wordsBrokenInside(): List<String> = textLayouts().flatMap { layout ->
    val text = layout.layoutInput.text.text
    (0 until layout.lineCount - 1).map { layout.getLineEnd(it) }
        .filter { end -> end in 1 until text.length && text[end - 1].isLetterOrDigit() && text[end].isLetterOrDigit() }
        .map { end -> "${text.substring(0, end).takeLast(20)}|${text.substring(end).take(20)}" }
}

/** No text is clipped or ellipsized, and nothing tappable is under the 48 dp floor. */
internal fun ComposeUiTest.assertNothingCutOffAndEveryTargetLargeEnough(minimumTouchTargetPx: Float = 48 * PIXELS_PER_DP) {
    textLayouts().forEach { assertTrue(it.isWhollyInsideItsBox(), "cut off: ${it.layoutInput.text}") }
    onAllNodes(hasClickAction()).fetchSemanticsNodes().forEach { node ->
        assertTrue(node.size.width >= minimumTouchTargetPx && node.size.height >= minimumTouchTargetPx, "touch target ${node.config} is ${node.size}")
    }
}

/** On screen from its first to its last pixel, not only a corner of it. */
internal fun ComposeUiTest.assertWhollyOnScreen(testTag: String) {
    val node = onNodeWithTag(testTag).fetchSemanticsNode()
    val visible = node.boundsInRoot
    val roundingPx = 1f
    assertTrue(visible.height >= node.size.height - roundingPx && visible.width >= node.size.width - roundingPx, "$testTag: ${node.size} drawn, $visible visible")
}
