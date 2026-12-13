package com.minimappr.field.session

import com.minimappr.field.ffi.FieldFfiException
import com.minimappr.field.ffi.FieldMeshDevice
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.FieldStage1Mode
import com.minimappr.field.ffi.defaultFieldMeshTuning
import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.ffi.setChainMemberEnabled
import com.minimappr.field.ffi.stage1ModesForSoundCategories
import com.minimappr.field.models.FieldModelMemberIds
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** Settings → sound categories → the chain members a host runs and the Stage-1 triggers they need. */
class SoundCategorySessionSetupTest {
    private val birdsAndDrone = listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE)

    private fun hostLaunch(categories: List<FieldReportableSoundCategory>?, chainJson: String? = null, models: List<String>? = null) =
        SessionLaunchParameters(
            role = SessionLaunchRole.HOST, airTemperatureC = 20.0, runId = "run", classifierChainJson = chainJson,
            enabledClassifierMembers = models, reportableSoundCategories = categories,
        )

    private fun hostDevice(categories: List<FieldReportableSoundCategory>, chainJson: String): FieldMeshDevice {
        val setup = FieldSessionIdentity.newHost().deviceSetup("jvm-test", "0", rollingBufferSeconds = 2, reportableSoundCategories = categories)
        return FieldMeshDevice(setup, defaultFieldMeshTuning(), 0L, hostSessionClassifierMembers(chainJson))
    }

    @Test
    fun aBirdsSessionRunsBirdnetEvenWhenTheSavedChainHasItSwitchedOff() {
        val birdnetOff = setChainMemberEnabled(defaultFieldPhoneClassifierChainJson(), FieldModelMemberIds.BIRDNET, false)
        // Before categories drove the members, this chain reached the host as-is and the host refused the session.
        assertFailsWith<FieldFfiException.InvalidArgument> { hostDevice(listOf(FieldReportableSoundCategory.BIRDS), birdnetOff) }

        val launch = hostLaunch(listOf(FieldReportableSoundCategory.BIRDS), chainJson = birdnetOff)
        val chainJson = launch.effectiveClassifierChainJson()
        assertEquals(listOf(FieldModelMemberIds.BIRDNET), enabledClassifierMemberIds(chainJson))
        hostDevice(launch.effectiveReportableSoundCategories(), chainJson).use { device ->
            val settings = device.sessionSettings()!!
            assertEquals(listOf(FieldReportableSoundCategory.BIRDS), settings.reportableSoundCategories)
            assertEquals(listOf(FieldStage1Mode.BIRDS), settings.stage1Modes)
        }
    }

    @Test
    fun droneAddsYamnetTheDroneHeadAndTheLowBandTrigger() {
        val launch = hostLaunch(birdsAndDrone)
        val chainJson = launch.effectiveClassifierChainJson()
        assertEquals(listOf(FieldModelMemberIds.BIRDNET, FieldModelMemberIds.YAMNET, FieldModelMemberIds.DRONE_HEAD), enabledClassifierMemberIds(chainJson))
        assertEquals(listOf(FieldStage1Mode.BIRDS, FieldStage1Mode.LOW_BAND), stage1ModesForSoundCategories(birdsAndDrone))
        hostDevice(birdsAndDrone, chainJson).use { device ->
            assertEquals(listOf(FieldStage1Mode.BIRDS, FieldStage1Mode.LOW_BAND), device.sessionSettings()!!.stage1Modes)
        }
    }

    @Test
    fun gunshotsAloneRunOnlyYamnetAndThresholdsSurvive() {
        val chainJson = chainJsonForSoundCategories(defaultFieldPhoneClassifierChainJson(), listOf(FieldReportableSoundCategory.GUNSHOT_EXPLOSION))
        assertEquals(listOf(FieldModelMemberIds.YAMNET), enabledClassifierMemberIds(chainJson))
        val yamnetThreshold = { json: String -> parseFieldPhoneClassifierChain(json).members.single { it.memberId == FieldModelMemberIds.YAMNET }.minConfidence }
        assertEquals(yamnetThreshold(defaultFieldPhoneClassifierChainJson()), yamnetThreshold(chainJson))
    }

    @Test
    fun scriptedLaunchesDeriveCategoriesFromModelsOrDefaultToBirds() {
        assertEquals(listOf(FieldReportableSoundCategory.BIRDS), hostLaunch(categories = null).effectiveReportableSoundCategories())
        val drone = hostLaunch(categories = null, models = listOf("yamnet", "drone_head"))
        assertEquals(listOf(FieldReportableSoundCategory.DRONE, FieldReportableSoundCategory.GUNSHOT_EXPLOSION), drone.effectiveReportableSoundCategories())
        val failure = assertFailsWith<IllegalArgumentException> { hostLaunch(categories = null, models = emptyList()).effectiveReportableSoundCategories() }
        assertTrue(failure.message!!.contains("cover no sound category"), failure.message)
        assertFailsWith<IllegalArgumentException> { hostLaunch(categories = emptyList()).effectiveReportableSoundCategories() }
    }

    @Test
    fun theSoundCategoriesExtraRoundTripsAndRefusesUnknownNames() {
        val launch = hostLaunch(birdsAndDrone)
        val parsed = parseSessionLaunchParameters(LaunchExtraValues(launch.toLaunchExtraMap()::get), SessionLaunchRole.SOLO_CAPTURE, 0.0) { "run" }
        assertEquals(birdsAndDrone, parsed.reportableSoundCategories)
        assertEquals(listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.GUNSHOT_EXPLOSION), parseSoundCategoriesSelection(" gunshot_explosion, birds"))
        assertFailsWith<IllegalArgumentException> { parseSoundCategoriesSelection("birds,owls") }
    }
}
