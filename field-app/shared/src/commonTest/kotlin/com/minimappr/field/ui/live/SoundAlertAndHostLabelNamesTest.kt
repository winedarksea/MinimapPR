package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldEmbeddingHeadLabels
import com.minimappr.field.classify.FieldHostLabelNameLogger
import com.minimappr.field.classify.FieldSessionLabelNameLookup
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldPictureCallModelLabel
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldSessionLabelName
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.ui.FieldSoundAlertPolicy
import com.minimappr.field.ui.FieldSoundAlertPost
import com.minimappr.field.ui.FieldSoundNotificationChannel
import com.minimappr.field.ui.NotificationSoundAlert
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.robinId
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.notificationChannelFor
import com.minimappr.field.ui.soundAlerts
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** Alerting notification channel per category, and label names a joiner reads from the host's log. */
class SoundAlertAndHostLabelNamesTest {
    private val configuration = LiveTestPictures.liveViewConfiguration
    private val robin = sessionLabelId(FieldClassifierModelIds.BIRDNET, robinId)
    private val drone = sessionLabelId(FieldClassifierModelIds.DRONE_HEAD, 1u)

    /** The host's own files: BirdNET names and the drone head's labels. */
    private val hostNames = FieldSessionLabelNameLookup(
        LiveTestPictures.names, yamnetClassMap = null,
        droneHeadLabels = FieldEmbeddingHeadLabels(listOf("ambient", "drone", "coyote"), negativeLabel = "ambient"),
    )

    private val robinThenDrone = picture(
        emptyList(), emptyList(),
        listOf(
            call(1u, 80 * SECOND_NS, 0.7f, listOf(selfId), label = robin),
            call(2u, 90 * SECOND_NS, 0.9f, listOf(selfId, partnerId), label = drone)
                .copy(bestLabelPerModelFamily = listOf(FieldPictureCallModelLabel(FieldClassifierModelIds.DRONE_HEAD, drone, 0.9f))),
        ),
    )

    @Test
    fun birdsStaySilentAndDronesAndGunshotsAlert() {
        assertEquals(FieldSoundNotificationChannel.SILENT_CAPTURE, notificationChannelFor(FieldReportableSoundCategory.BIRDS))
        assertEquals(FieldSoundNotificationChannel.SOUND_ALERT, notificationChannelFor(FieldReportableSoundCategory.DRONE))
        assertEquals(FieldSoundNotificationChannel.SOUND_ALERT, notificationChannelFor(FieldReportableSoundCategory.GUNSHOT_EXPLOSION))
    }

    @Test
    fun onlyTheSessionsAlertingCategoriesPostAnAlert() {
        val alerts = robinThenDrone.soundAlerts(hostNames, listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE), configuration)
        assertEquals(listOf(FieldReportableSoundCategory.DRONE), alerts.map { it.category })
        assertTrue(alerts.single().title.startsWith("Drone"), alerts.single().title)
        assertTrue(robinThenDrone.soundAlerts(hostNames, listOf(FieldReportableSoundCategory.BIRDS), configuration).isEmpty(), "drones not selected")
    }

    @Test
    fun theHostLogsEachCallLabelItCanNameOnce() {
        val logged = mutableListOf<List<FieldSessionLabelName>>()
        val logger = FieldHostLabelNameLogger { logged += it }
        logger.onPicture(robinThenDrone, hostNames)
        logger.onPicture(robinThenDrone, hostNames)
        assertEquals(listOf(listOf(robin, drone)), logged.map { batch -> batch.map { it.labelId } })
        val droneName = logged.single().single { it.labelId == drone }
        assertEquals(FieldSessionLabelName(drone, "Drone", "drone", FieldSessionLabelNameLookup.DRONE_HEAD_TAXON_GROUP), droneName)
    }

    @Test
    fun aJoinerWithoutTheModelShowsTheNameTheHostLogged() {
        val hostLogged = mutableListOf<FieldSessionLabelName>()
        FieldHostLabelNameLogger { hostLogged += it }.onPicture(robinThenDrone, hostNames)
        val joinerPicture = robinThenDrone.copy(ownNodeId = partnerId, labelNames = hostLogged.sortedBy { it.labelId })
        fun joinerScreen(picture: com.minimappr.field.ffi.FieldSessionPicture) = liveScreenModel(
            FieldServiceStatus(
                mode = FieldServiceMode.SESSION,
                session = FieldSessionStatus(isHost = false, picture = picture),
                speciesNames = FieldSpeciesNameLookup.NONE,
            ),
            configuration, LiveTestPictures.screenConfiguration, LiveEntityPositionUncertaintyReader.FROM_PICTURE,
        )
        val withoutHostNames = joinerScreen(robinThenDrone.copy(ownNodeId = partnerId))
        assertTrue(withoutHostNames.droneCards.isEmpty() && withoutHostNames.birdCards.all { it.commonName.startsWith("label ") })

        val screen = joinerScreen(joinerPicture)
        assertEquals(listOf("Drone"), screen.droneCards.map { it.commonName })
        assertEquals(listOf("American Robin"), screen.birdCards.map { it.commonName })
    }

    @Test
    fun aNewDroneCallSoundsAgainButNotMoreOftenThanTheConfiguredInterval() {
        val intervalMs = 60_000L
        val policy = FieldSoundAlertPolicy(intervalMs)
        fun drone(callId: ULong, text: String = "NE") = NotificationSoundAlert(FieldReportableSoundCategory.DRONE, "Drone 0.9", text, callId)
        assertEquals(FieldSoundAlertPost.AUDIBLE, policy.decide(drone(2u), 0L))
        assertEquals(FieldSoundAlertPost.NONE, policy.decide(drone(2u), 1_000L), "same event, same words")
        assertEquals(FieldSoundAlertPost.SILENT_UPDATE, policy.decide(drone(2u, "E"), 2_000L), "words alone never sound")
        assertEquals(FieldSoundAlertPost.SILENT_UPDATE, policy.decide(drone(3u), 30_000L), "new call inside the interval")
        assertEquals(FieldSoundAlertPost.AUDIBLE, policy.decide(drone(4u), intervalMs), "new call after the interval")
        val gunshot = NotificationSoundAlert(FieldReportableSoundCategory.GUNSHOT_EXPLOSION, "Gunshot", "N", 5u)
        assertEquals(FieldSoundAlertPost.AUDIBLE, policy.decide(gunshot, intervalMs + 1), "intervals are per category")
        var cancelled = false
        policy.stop { cancelled = true }
        assertTrue(cancelled)
        val postedAfterStop = mutableListOf<FieldSoundAlertPost>()
        policy.decideAndPost(drone(6u), intervalMs * 3) { postedAfterStop += it }
        assertTrue(postedAfterStop.isEmpty(), "a collector racing the stop posts nothing after the cancel")
        policy.start()
        assertEquals(FieldSoundAlertPost.AUDIBLE, policy.decide(drone(4u), intervalMs + 2), "a new session starts fresh")
    }

    @Test
    fun aRefusedLogIsRetriedAndOnlyTheHostLogs() {
        var refuse = true
        val logged = mutableListOf<List<FieldSessionLabelName>>()
        val logger = FieldHostLabelNameLogger { names ->
            if (refuse) throw FieldFfiException.InvalidArgument("the host has no session yet")
            logged += names
        }
        logger.onPicture(robinThenDrone, hostNames)
        assertTrue(logged.isEmpty())
        refuse = false
        logger.onPicture(robinThenDrone.copy(hostNodeId = partnerId), hostNames)
        assertTrue(logged.isEmpty(), "a phone that is no longer host does not log")
        logger.onPicture(robinThenDrone, hostNames)
        assertEquals(listOf(listOf(robin, drone)), logged.map { batch -> batch.map { it.labelId } })

        val failing = FieldHostLabelNameLogger { throw FieldFfiException.ProtocolFrame("bad frame") }
        assertFailsWith<FieldFfiException.ProtocolFrame> { failing.onPicture(robinThenDrone, hostNames) }
    }
}
