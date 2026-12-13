package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.ui.phoneName
import com.minimappr.field.ui.theme.FieldStatusTone

enum class LiveStatusDetailKind { TRANSPORT, CLOCKS, GEOMETRY, LAST_CALL }

/** One row under the headline: clock health, layout freshness or the last call's result, each kept separate. */
data class LiveStatusDetail(val kind: LiveStatusDetailKind, val text: String, val tone: FieldStatusTone)

/**
 * A transport row once the cloud relay refused the session for good; clock
 * and layout rows once the picture has a partner; the last-call row once a
 * call exists. Empty solo; only the transport row before the first picture.
 */
internal fun liveStatusDetails(
    session: FieldSessionStatus?,
    solo: Boolean,
    statusConfiguration: LiveStatusConfiguration = LiveStatusConfiguration(),
): List<LiveStatusDetail> {
    if (solo) return emptyList()
    val transportDetail = if (session?.relaySessionCapReached == true) {
        LiveStatusDetail(LiveStatusDetailKind.TRANSPORT, LiveUserFacingText.RELAY_SESSION_CAP_REACHED, FieldStatusTone.WARNING)
    } else {
        null
    }
    val picture = session?.picture ?: return listOfNotNull(transportDetail)
    return buildList {
        if (transportDetail != null) add(transportDetail)
        if (picture.nodes.any { it.nodeId != picture.ownNodeId }) {
            add(picture.clockDetail(statusConfiguration))
            add(picture.geometryDetail(statusConfiguration))
        }
        picture.lastCall()?.let { add(lastCallDetail(it)) }
    }
}

private fun FieldSessionPicture.clockDetail(configuration: LiveStatusConfiguration): LiveStatusDetail {
    val health = clockHealth()
    if (!health.allSynced) {
        val names = health.unsyncedNodeIds.map { phoneName(it) }
        return LiveStatusDetail(LiveStatusDetailKind.CLOCKS, LiveUserFacingText.clocksNotSynced(names), FieldStatusTone.WARNING)
    }
    val worst = health.worstOffsetSigmaSeconds
        ?: return LiveStatusDetail(LiveStatusDetailKind.CLOCKS, LiveUserFacingText.CLOCKS_SYNCED, FieldStatusTone.OK)
    val worstText = LiveUserFacingText.clockSigma(worst, configuration.clockSigmaMicrosecondDisplayBelowSeconds)
    return if (worst > configuration.clockOffsetSigmaLooseAboveSeconds) {
        LiveStatusDetail(LiveStatusDetailKind.CLOCKS, LiveUserFacingText.clocksLoose(worstText), FieldStatusTone.WARNING)
    } else {
        LiveStatusDetail(LiveStatusDetailKind.CLOCKS, LiveUserFacingText.clocksSyncedWorst(worstText), FieldStatusTone.OK)
    }
}

private fun FieldSessionPicture.geometryDetail(configuration: LiveStatusConfiguration): LiveStatusDetail =
    when (val state = geometryState(configuration)) {
        LiveGeometryState.NotRanged ->
            LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, LiveUserFacingText.LAYOUT_NOT_RANGED, FieldStatusTone.WARNING)
        LiveGeometryState.SelfNotPlaced ->
            LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, LiveUserFacingText.THIS_PHONE_NOT_PLACED, FieldStatusTone.WARNING)
        is LiveGeometryState.Stale ->
            LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, LiveUserFacingText.layoutStale(LiveUserFacingText.age(state.layoutAgeSeconds)), FieldStatusTone.WARNING)
        is LiveGeometryState.PairOnly ->
            LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, LiveUserFacingText.layoutPairOnly(LiveUserFacingText.age(state.layoutAgeSeconds)), FieldStatusTone.OK)
        is LiveGeometryState.Collinear ->
            LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, LiveUserFacingText.phonesInALine(phoneName(state.phoneToMoveNodeId)), FieldStatusTone.WARNING)
        is LiveGeometryState.Usable ->
            LiveStatusDetail(LiveStatusDetailKind.GEOMETRY, LiveUserFacingText.layoutFresh(LiveUserFacingText.age(state.layoutAgeSeconds)), FieldStatusTone.OK)
    }

private fun lastCallDetail(lastCall: LiveLastCall): LiveStatusDetail {
    val result = when (lastCall.result) {
        LiveLastCallResult.LOCATED -> LiveUserFacingText.LAST_CALL_LOCATED
        LiveLastCallResult.DIRECTION_ONLY -> LiveUserFacingText.LAST_CALL_DIRECTION_ONLY
        LiveLastCallResult.HEARD_ONLY ->
            if (lastCall.localizable) LiveUserFacingText.LAST_CALL_HEARD_ONLY else LiveUserFacingText.LAST_CALL_HEARD_ONLY_SCORE_TOO_LOW
    }
    val age = lastCall.ageSeconds?.let { LiveUserFacingText.age(it) }
    // A located call is the goal; anything less is shown plainly, not as a fault.
    val tone = if (lastCall.result == LiveLastCallResult.LOCATED) FieldStatusTone.OK else FieldStatusTone.NEUTRAL
    return LiveStatusDetail(LiveStatusDetailKind.LAST_CALL, LiveUserFacingText.lastCall(age, result), tone)
}
