package com.minimappr.field.ui.live

import com.minimappr.field.classify.BirdnetV3Label
import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldRegionalCheckState
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.FieldSessionLabelNameLookup
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.classify.birdnetRowOfSessionLabelId
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.detection
import com.minimappr.field.ui.live.LiveTestPictures.dogId
import com.minimappr.field.ui.live.LiveTestPictures.humanId
import com.minimappr.field.ui.live.LiveTestPictures.names
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.wrenId
import com.minimappr.field.ui.soundAlerts
import com.minimappr.field.ui.withAgeText
import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** F1: the headline is one bird call, newest by capture time, and the lock screen shows the same one. */
class LiveHeadlineCallTest {
    private val configuration = LiveTestPictures.liveViewConfiguration
    private val unnamedId = 9_999u

    /** The headline through the Live screen's model, checked against the notification each time. */
    private fun headlineOf(
        picture: FieldSessionPicture,
        lookup: FieldSpeciesNameLookup = names,
        regional: FieldRegionalPicture = FieldRegionalPicture.INACTIVE,
    ): LiveHeadlineCall? {
        val status = FieldServiceStatus(
            mode = FieldServiceMode.SESSION, session = FieldSessionStatus(isHost = true, picture = picture, callCaptureTimesNs = picture.callCaptureTimesNs()), speciesNames = lookup, regional = regional,
        )
        val headline = liveScreenModel(status, configuration, LiveTestPictures.screenConfiguration, LiveEntityPositionUncertaintyReader.FROM_PICTURE).headlineCall
        assertEquals(headline?.callId, picture.notificationSpecies(lookup, configuration, regional)?.callId, "headline and lock screen name the same call")
        return headline
    }

    private fun calls(vararg calls: FieldPictureCall) = picture(emptyList(), emptyList(), calls.toList())

    @Test
    fun twoRobinsFiveSecondsApartKeepTheirOwnPhonesTimeAndBearing() {
        val p = picture(
            listOf(bearing(40 * PI / 180, partnerId, 90 * SECOND_NS, callId = 1u), bearing(150 * PI / 180, selfId, 95 * SECOND_NS, callId = 2u)),
            emptyList(),
            listOf(
                call(1u, 90 * SECOND_NS, 0.9f, listOf(selfId), bearingCallId = 1u),
                call(2u, 95 * SECOND_NS, 0.6f, listOf(partnerId), bearingCallId = 2u),
            ),
        )
        val headline = assertNotNull(headlineOf(p))
        assertEquals(2uL, headline.callId)
        assertEquals(listOf(partnerId), headline.heardByNodeIds)
        assertEquals(listOf("SM-A037F"), headline.heardBy)
        assertEquals(0.6f, headline.score)
        assertEquals(95 * SECOND_NS, headline.captureSessionTimeNs)
        assertEquals("5 s ago", headline.timeText())
        assertEquals("30° off the line, this phone's end (±3°)", headline.bearingText)
        assertEquals("30° toward this phone (±3°)", p.notificationSpecies(names, configuration)?.text)
    }

    @Test
    fun aCallWithoutItsOwnBearingShowsNoneAndNamesOnlyItsOwnPhones() {
        val p = picture(
            listOf(bearing(0.7, partnerId, 90 * SECOND_NS, callId = 1u)),
            emptyList(),
            listOf(call(1u, 90 * SECOND_NS, 0.9f, listOf(selfId, partnerId), bearingCallId = 1u), call(2u, 95 * SECOND_NS, 0.6f, listOf(partnerId))),
        )
        val headline = assertNotNull(headlineOf(p))
        assertEquals(2uL, headline.callId)
        assertNull(headline.bearingText)
        assertNull(headline.shortBearingText)
        assertEquals("heard by SM-A037F", p.notificationSpecies(names, configuration)?.text)
    }

    @Test
    fun aLateReportOfAnEarlierSoundDoesNotReplaceTheHeadline() {
        val p = calls(call(1u, 95 * SECOND_NS, 0.6f, listOf(selfId)), call(2u, 80 * SECOND_NS, 0.9f, listOf(partnerId), label = wrenId))
        assertEquals(1uL, headlineOf(p)?.callId)
        // The same species: its card must not go back to the late report's age either.
        val sameSpecies = calls(call(1u, 95 * SECOND_NS, 0.6f, listOf(selfId)), call(2u, 80 * SECOND_NS, 0.9f, listOf(partnerId)))
        assertEquals(1uL, headlineOf(sameSpecies)?.callId)
        assertEquals(5.0, sameSpecies.speciesRows(names, configuration).single().ageSeconds)
    }

    @Test
    fun aLateReportTimedOnlyByItsWindowDoesNotReplaceTheHeadline() {
        val p = picture(
            emptyList(),
            listOf(detection(partnerId, 80 * SECOND_NS, 0.9f, callId = 2u)),
            listOf(call(1u, 95 * SECOND_NS, 0.6f, listOf(selfId)), call(2u, null, 0.9f, listOf(partnerId))),
        )
        assertEquals(1uL, headlineOf(p)?.callId)
    }

    @Test
    fun anUnusualThirteenthSpeciesIsTheHeadlineAndIsMarkedInPlace() {
        val rows = (100 until 113)
        val thirteenBirds = FieldSpeciesNameLookup { row -> if (row in rows) BirdnetV3Label("b$row", "Avis $row", "Bird $row", "Aves") else null }
        val lookup = FieldSessionLabelNameLookup(thirteenBirds, yamnetClassMap = null, droneHeadLabels = null)
        val unusualRow = rows.last
        val regional = FieldRegionalPicture(
            FieldRegionalCheckState.ACTIVE, 48, 0.03f, FieldSessionRegion(45.0, -93.3, 48u),
            FloatArray(unusualRow + 1) { if (it == unusualRow) 0.001f else 0.9f }, ::birdnetRowOfSessionLabelId,
        )
        val p = picture(
            emptyList(), emptyList(),
            rows.mapIndexed { index, row ->
                call((index + 1).toULong(), (50L + index) * SECOND_NS, 0.8f, listOf(selfId), label = sessionLabelId(FieldClassifierModelIds.BIRDNET, row.toUInt()))
            },
        )
        val headline = assertNotNull(headlineOf(p, lookup, regional))
        assertEquals("Bird $unusualRow", headline.commonName)
        assertTrue(headline.unusualHere)
        assertEquals("Bird $unusualRow 0.8 (unusual here)", p.notificationSpecies(lookup, configuration, regional)?.title)
    }

    @Test
    fun voicesUnnamedSoundsAndOtherSoundsAreNeverTheHeadline() {
        val robin = call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId))
        for (label in listOf(humanId, unnamedId, dogId, null)) {
            val excluded = call(2u, 95 * SECOND_NS, 0.99f, listOf(selfId), label = label)
            assertEquals(1uL, headlineOf(calls(robin, excluded))?.callId, "label $label newest")
            assertNull(headlineOf(calls(excluded)), "label $label alone")
        }
    }

    @Test
    fun withoutASessionClockTheOrderIsAsReceivedAndNoAgeIsShown() {
        val untimed = calls(call(1u, null, 0.7f, listOf(selfId)), call(2u, null, 0.6f, listOf(partnerId), label = wrenId)).copy(sessionTimeNs = null)
        // Call times without a session "now" cannot be aged, so they must not order the calls either.
        val noNow = calls(call(1u, 95 * SECOND_NS, 0.7f, listOf(selfId)), call(2u, 80 * SECOND_NS, 0.6f, listOf(partnerId), label = wrenId)).copy(sessionTimeNs = null)
        for (p in listOf(untimed, noNow)) {
            val headline = assertNotNull(headlineOf(p))
            assertEquals(2uL, headline.callId)
            assertNull(headline.captureSessionTimeNs)
            assertNull(headline.ageSeconds)
            assertEquals("received, time unknown", headline.timeText())
            assertEquals("heard by SM-A037F · received, time unknown", p.notificationSpecies(names, configuration)?.withAgeText(p.sessionTimeNs)?.text)
        }
    }

    @Test
    fun aCallFromAPhoneWithoutAClockLeadsUntilALaterTimedCallArrives() {
        val timed = call(1u, 90 * SECOND_NS, 0.7f, listOf(selfId))
        val untimed = call(2u, null, 0.6f, listOf(partnerId))
        val untimedHeadline = assertNotNull(headlineOf(calls(timed, untimed)))
        assertEquals(2uL, untimedHeadline.callId)
        assertEquals("received, time unknown", untimedHeadline.timeText())
        assertEquals(2uL, headlineOf(calls(timed, untimed, call(3u, 80 * SECOND_NS, 0.7f, listOf(selfId))))?.callId, "a late report changes nothing")
        assertEquals(3uL, headlineOf(calls(timed, untimed, call(3u, 92 * SECOND_NS, 0.7f, listOf(selfId))))?.callId)
        assertEquals(2uL, headlineOf(calls(call(1u, null, 0.6f, listOf(partnerId)), call(2u, 90 * SECOND_NS, 0.7f, listOf(selfId))))?.callId)
    }

    @Test
    fun droneAndGunshotAlertsStayApartFromTheHeadline() {
        val droneId = sessionLabelId(FieldClassifierModelIds.DRONE_HEAD, 0u)
        val robinId = sessionLabelId(FieldClassifierModelIds.BIRDNET, LiveTestPictures.robinId)
        val lookup = FieldSpeciesNameLookup { id ->
            when (id) {
                droneId.toInt() -> FieldSessionLabelNameLookup.droneHeadLabel("drone")
                robinId.toInt() -> names.labelFor(LiveTestPictures.robinId.toInt())
                else -> null
            }
        }
        // The second drone report is late: still an event for the alert, whatever its capture time.
        val p = calls(
            call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId), label = robinId),
            call(2u, 95 * SECOND_NS, 0.9f, listOf(selfId), label = droneId),
            call(3u, 85 * SECOND_NS, 0.8f, listOf(selfId), label = droneId),
        )
        assertEquals(1uL, headlineOf(p, lookup)?.callId)
        val alert = p.soundAlerts(lookup, listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE), configuration).single()
        assertEquals(FieldReportableSoundCategory.DRONE, alert.category)
        assertEquals(3uL, alert.newestCallId)
        assertEquals("Drone 0.8", alert.title)
    }

    @Test
    fun aCutListSaysSoAndShowsEveryRowOnRequest() {
        val thirteen = (1..13).toList()
        assertEquals((1..12).toList(), thirteen.shownRows(maximumRowCount = 12, showAll = false))
        assertEquals(thirteen, thirteen.shownRows(maximumRowCount = 12, showAll = true))
        assertTrue(thirteen.isCutAt(12))
        assertTrue(!thirteen.take(12).isCutAt(12), "nothing is cut at exactly the cap, so nothing to offer")
        assertEquals("Show all recent (13)", LiveUserFacingText.showAllRecent(13))
    }
}
