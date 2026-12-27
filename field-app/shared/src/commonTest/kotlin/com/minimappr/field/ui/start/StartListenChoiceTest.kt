package com.minimappr.field.ui.start

import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.models.FieldModelCatalog
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.ui.settings.ClassifierChainParseResult
import com.minimappr.field.ui.settings.FakeClassifierChainEditor
import com.minimappr.field.ui.start.StartModelFixtures.memberState
import com.minimappr.field.ui.start.StartModelFixtures.ready
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse

/** The line under Listen names what this phone would really name if started now. */
class StartListenChoiceTest {
    private val birds = FieldReportableSoundCategory.BIRDS
    private val drone = FieldReportableSoundCategory.DRONE
    private val allOn = FakeClassifierChainEditor().parseMembers("birdnet||1|0.25;yamnet||1|0.25;drone_head|yamnet|1|0.5")

    private fun models(birdnet: FieldModelFileState = ready, yamnet: FieldModelFileState = ready, droneHead: FieldModelFileState = ready) = listOf(
        memberState(FieldModelCatalog.birdnet, birdnet),
        memberState(FieldModelCatalog.yamnet, yamnet),
        memberState(FieldModelCatalog.droneHead, droneHead),
    )

    @Test
    fun theButtonIsTheSameForEverySoundAndTheLineUnderItNamesThem() {
        fun choice(vararg chosen: FieldReportableSoundCategory) = startListenChoice(allOn, models(), chosen.toList())
        for (chosen in listOf(choice(birds), choice(drone), choice(drone, birds))) assertEquals("Start listening" to true, chosen.title to chosen.namesSounds)
        assertEquals("Sounds to report: birds", choice(birds).soundsText)
        assertEquals("Sounds to report: drones", choice(drone).soundsText)
        assertEquals("Sounds to report: birds and drones", choice(drone, birds).soundsText)
        assertEquals("Sounds to report: birds, drones and gunshots", choice(*FieldReportableSoundCategory.entries.toTypedArray()).soundsText)
    }

    @Test
    fun aKindWithoutAllItsModelsIsNotPromised() {
        assertEquals("Sounds to report: birds. Not ready: drones", startListenChoice(allOn, models(droneHead = FieldModelFileState.Missing), listOf(birds, drone)).soundsText)
        assertEquals("Sounds to report: drones. Not ready: birds", startListenChoice(allOn, models(birdnet = FieldModelFileState.Downloading(1, 2)), listOf(birds, drone)).soundsText)
    }

    @Test
    fun withNoUsableModelItSaysNamesAreMissing() {
        val nothingReady = listOf(
            startListenChoice(allOn, models(birdnet = FieldModelFileState.Missing), listOf(birds)),
            startListenChoice(allOn, emptyList(), listOf(birds)),
            startListenChoice(ClassifierChainParseResult.Invalid("bad json"), models(), listOf(birds)),
        )
        nothingReady.forEach {
            assertEquals("Listen without names", it.title)
            assertFalse(it.namesSounds)
            assertEquals("Sounds to report: birds (not ready)", it.soundsText)
        }
    }
}
