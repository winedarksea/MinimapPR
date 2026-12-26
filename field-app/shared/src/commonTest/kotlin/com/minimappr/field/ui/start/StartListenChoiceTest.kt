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

/** The Listen button names what this phone would really name if started now. */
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
    fun theChosenKindsAreNamed() {
        assertEquals("Listen for birds", startListenChoice(allOn, models(), listOf(birds)).title)
        assertEquals("Listen for drones", startListenChoice(allOn, models(), listOf(drone)).title)
        assertEquals("Listen for birds and drones", startListenChoice(allOn, models(), listOf(drone, birds)).title)
        assertEquals("Listen for birds, drones and gunshots", startListenChoice(allOn, models(), FieldReportableSoundCategory.entries).title)
    }

    @Test
    fun aKindWithoutAllItsModelsIsNotPromised() {
        assertEquals("Listen for birds", startListenChoice(allOn, models(droneHead = FieldModelFileState.Missing), listOf(birds, drone)).title)
        assertEquals("Listen for drones", startListenChoice(allOn, models(birdnet = FieldModelFileState.Downloading(1, 2)), listOf(birds, drone)).title)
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
        }
    }
}
