package com.minimappr.field.session

import com.minimappr.field.FieldSessionConfiguration
import com.minimappr.field.capture.CaptureBlock
import com.minimappr.field.classify.FieldRegionalCheckState
import com.minimappr.field.classify.FieldRegionalPicture
import com.minimappr.field.classify.ScoredSpecies
import com.minimappr.field.classify.birdnetRowOfSessionLabelId
import com.minimappr.field.ffi.FieldPictureCall
import com.minimappr.field.ffi.FieldSessionRegion
import com.minimappr.field.settings.DEFAULT_REPORTABLE_SOUND_CATEGORIES
import com.minimappr.field.ui.live.LiveTestPictures
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking

private const val WAIT_LIMIT_SECONDS = 5L
private const val BLOCK_SAMPLE_COUNT = 960

/** The list of species unlikely here takes a phone long to make. Nothing else may wait for it, least of all capture. */
class SlowSpeciesListTest {
    private val started = CountDownLatch(1)
    private val mayFinish = CountDownLatch(1)
    @Volatile private var finishedInTime = false

    /** Wrens are rare; the list is ready only after [mayFinish]. */
    private val slowRegional = FieldRegionalPicture(
        FieldRegionalCheckState.ACTIVE, 48, 0.03f, 0.7f, FieldSessionRegion(45.0, -93.3, 48u),
        FloatArray(LiveTestPictures.wrenId.toInt() + 1) { Float.NaN }.also { it[LiveTestPictures.wrenId.toInt()] = 0.001f },
        ::birdnetRowOfSessionLabelId,
    ) { rows ->
        started.countDown()
        finishedInTime = mayFinish.await(WAIT_LIMIT_SECONDS, TimeUnit.SECONDS)
        rows
    }

    private fun controller() = FieldSessionController(
        FieldSessionIdentity.newHost().deviceSetup("synthetic", "test", rollingBufferSeconds = 20, reportableSoundCategories = DEFAULT_REPORTABLE_SOUND_CATEGORIES, canEmitChirps = false, canClassify = false),
        SessionLaunchParameters(role = SessionLaunchRole.SOLO_CAPTURE, airTemperatureC = 20.0, runId = "slow-list").meshTuning(),
        FieldSessionConfiguration(), transport = null, playback = null, monotonicNanoTime = System::nanoTime,
    )

    private fun applyingSlowlyOn(controller: FieldSessionController, meanwhile: () -> Unit) {
        val applying = thread { controller.applyRegionallyUnlikelySpecies(slowRegional) }
        assertTrue(started.await(WAIT_LIMIT_SECONDS, TimeUnit.SECONDS))
        meanwhile()
        mayFinish.countDown()
        applying.join()
    }

    @Test
    fun captureGoesOnWhileTheSpeciesListIsMade() = controller().use { controller ->
        applyingSlowlyOn(controller) {
            controller.onCaptureBlock(CaptureBlock(0L, ShortArray(BLOCK_SAMPLE_COUNT)))
            controller.onCaptureTimestamp(0L, System.nanoTime())
            assertNotNull(controller.sessionPictureNow())
        }
        assertTrue(finishedInTime, "capture waited for the species list")
    }

    @Test
    fun aSessionClosedMeanwhileIgnoresTheList() {
        val controller = controller()
        applyingSlowlyOn(controller) { controller.close() }
        assertTrue(finishedInTime, "closing waited for the species list")
        assertNull(controller.sessionPictureNow())
    }

    @Test
    fun aNewerRegionIsNotReplacedByAnOlderListThatIsReadyLater() {
        assertTrue(wrenCallAfter { it.applyRegionallyUnlikelySpecies(LiveTestPictures.regionWhereWrensAreRare) }.regionallyUnlikely)
        val call = wrenCallAfter { controller -> applyingSlowlyOn(controller) { controller.applyRegionallyUnlikelySpecies(FieldRegionalPicture.INACTIVE) } }
        assertFalse(call.regionallyUnlikely)
    }

    private fun wrenCallAfter(applyRegions: (FieldSessionController) -> Unit): FieldPictureCall = runBlocking {
        val wren = ScoredSpecies(LiveTestPictures.wrenId.toInt(), "House Wren", "Troglodytes aedon", 0.9f)
        SoloSyntheticSession(truthGradedFakeClassifier(wren)).use { solo ->
            applyRegions(solo.controller)
            solo.world.birdCalls += SyntheticBirdCall(3L * SoloSyntheticSession.SECOND_NS, eastM = 5.0, northM = 3.0)
            val calls = assertNotNull(solo.pictureWithADetection()).calls
            assertEquals(1, calls.size, "$calls")
            calls.single()
        }
    }
}
