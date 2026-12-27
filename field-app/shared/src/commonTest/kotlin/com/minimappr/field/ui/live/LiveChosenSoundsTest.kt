package com.minimappr.field.ui.live

import com.minimappr.field.classify.FieldClassifierModelIds
import com.minimappr.field.classify.FieldEmbeddingHeadLabels
import com.minimappr.field.classify.FieldSessionLabelNameLookup
import com.minimappr.field.classify.YamnetClassMap
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.sessionLabelId
import com.minimappr.field.heard.HeardSessionCollector
import com.minimappr.field.heard.HeardSessionConfiguration
import com.minimappr.field.node.FieldServiceMode
import com.minimappr.field.node.FieldServiceStatus
import com.minimappr.field.session.FieldSessionStatus
import com.minimappr.field.session.callCaptureTimesNs
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.notificationSpecies
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull

/** A sound the user chose to have reported is shown as fully as a bird; one nobody chose is not. */
class LiveChosenSoundsTest {
    private val yamnet = YamnetClassMap.parse(sequenceOf("index,mid,display_name", "0,/m/09x0r,Speech", "1,/m/032s66,\"Gunshot, gunfire\""))
    private val names = FieldSessionLabelNameLookup(LiveTestPictures.names, yamnet, FieldEmbeddingHeadLabels(listOf("drone"), negativeLabel = null))
    private val robin = LiveTestPictures.robinId
    private val drone = sessionLabelId(FieldClassifierModelIds.DRONE_HEAD, 0u)
    private val speech = sessionLabelId(FieldClassifierModelIds.YAMNET, 0u)
    private val gunshot = sessionLabelId(FieldClassifierModelIds.YAMNET, 1u)

    private fun statusOf(chosen: List<FieldReportableSoundCategory>, labels: List<UInt>): FieldServiceStatus {
        val calls = labels.mapIndexed { index, label -> call((index + 1).toULong(), (80L + index) * SECOND_NS, 0.8f, listOf(selfId), label = label) }
        val heard = picture(emptyList(), emptyList(), calls)
        val session = FieldSessionStatus(isHost = true, picture = heard, callCaptureTimesNs = heard.callCaptureTimesNs(), sessionSettings = LiveTestPictures.sessionSettings(chosen))
        return FieldServiceStatus(mode = FieldServiceMode.SESSION, speciesNames = names, session = session)
    }

    private fun headline(status: FieldServiceStatus) = status.headlineCall(LiveTestPictures.liveViewConfiguration)?.commonName

    private fun heardList(status: FieldServiceStatus) =
        assertNotNull(HeardSessionCollector(HeardSessionConfiguration(), LiveTestPictures.liveViewConfiguration, 0L).finish(status, 100_000L)).calls.map { it.commonName }

    @Test
    fun chosenDronesAndGunshotsAreInTheHeadlineTheNotificationAndTheHeardList() {
        val status = statusOf(FieldReportableSoundCategory.entries, listOf(robin, drone, gunshot))
        assertEquals("Gunshot, gunfire", headline(status))
        assertEquals("Gunshot, gunfire 0.8", status.notificationSpecies(LiveTestPictures.liveViewConfiguration)?.title)
        assertEquals(listOf("Gunshot, gunfire", "Drone", "American Robin"), heardList(status))
    }

    @Test
    fun soundsNobodyChoseStayOut() {
        val status = statusOf(listOf(FieldReportableSoundCategory.BIRDS), listOf(robin, drone, gunshot))
        assertEquals("American Robin", headline(status))
        assertEquals(listOf("American Robin"), heardList(status))
    }

    @Test
    fun aVoiceStaysOutWhateverIsChosen() {
        val status = statusOf(FieldReportableSoundCategory.entries, listOf(drone, speech, LiveTestPictures.humanId))
        assertEquals("Drone", headline(status))
        assertEquals(listOf("Drone"), heardList(status))
    }
}
