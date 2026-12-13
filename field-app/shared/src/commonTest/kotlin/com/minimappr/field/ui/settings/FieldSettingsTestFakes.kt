package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldChirpScheduleMode
import com.minimappr.field.ffi.FieldChirpWaveformKind
import com.minimappr.field.ffi.FieldChirpWaveformSpec
import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelStore
import com.minimappr.field.models.FieldResolvedModelFile
import com.minimappr.field.settings.FieldDevicePreferences
import com.minimappr.field.settings.FieldSessionPreferences
import com.minimappr.field.settings.FieldSettingViolation
import com.minimappr.field.settings.FieldSettingsLimits
import com.minimappr.field.settings.FieldSettingsUpdateResult
import com.minimappr.field.settings.FieldSettingsValidator
import com.minimappr.field.settings.FieldUserSettings
import com.minimappr.field.settings.FieldUserSettingsStore
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * Chain editor fake over a compact text form, one member per `;`:
 * `memberId|parentId|on(1/0)|minConfidence`. Stands in for R2's FFI so the
 * screen logic is testable without the native library.
 */
class FakeClassifierChainEditor : ClassifierChainEditor {
    override fun parseMembers(chainJson: String): ClassifierChainParseResult {
        val rows = chainJson.split(';').filter { it.isNotBlank() }.map { it.split('|') }
        if (rows.isEmpty() || rows.any { it.size != FIELD_COUNT }) return ClassifierChainParseResult.Invalid("malformed fake chain")
        val switchedOnById = rows.associate { it[0] to (it[2] == "1") }
        return ClassifierChainParseResult.Parsed(
            rows.map { (memberId, parentId, on, confidence) ->
                val parent = parentId.ifEmpty { null }
                ClassifierChainMemberSummary(
                    memberId = memberId,
                    parentMemberId = parent,
                    switchedOn = on == "1",
                    enabled = on == "1" && (parent == null || switchedOnById[parent] == true),
                    minimumConfidence = confidence.toDouble(),
                    classifierModelId = MODEL_IDS_BY_MEMBER_ID.getValue(memberId),
                )
            },
        )
    }

    override fun setMemberEnabled(chainJson: String, memberId: String, enabled: Boolean) =
        editRow(chainJson, memberId) { row -> row.toMutableList().also { it[2] = if (enabled) "1" else "0" } }

    override fun setMemberMinimumConfidence(chainJson: String, memberId: String, minimumConfidence: Double): ClassifierChainEditResult {
        if (minimumConfidence !in 0.0..1.0) return ClassifierChainEditResult.Rejected("confidence must be within 0..1")
        return editRow(chainJson, memberId) { row -> row.toMutableList().also { it[3] = minimumConfidence.toString() } }
    }

    private fun editRow(chainJson: String, memberId: String, edit: (List<String>) -> List<String>): ClassifierChainEditResult {
        val rows = chainJson.split(';').map { it.split('|') }
        if (rows.none { it[0] == memberId }) return ClassifierChainEditResult.Rejected("unknown chain member \"$memberId\"")
        return ClassifierChainEditResult.Edited(rows.joinToString(";") { row -> (if (row[0] == memberId) edit(row) else row).joinToString("|") })
    }

    companion object {
        private const val FIELD_COUNT = 4
        private val MODEL_IDS_BY_MEMBER_ID: Map<String, UShort> = mapOf("birdnet" to 3u, "yamnet" to 4u, "drone_head" to 5u)

        /** Mirrors the default phone chain: BirdNET on, drone detection (YAMNet + head) off. */
        const val DEFAULT_CHAIN = "birdnet||1|0.25;yamnet||0|0.25;drone_head|yamnet|0|0.5"
    }
}

class FakeFieldSettingsValidator(
    override val limits: FieldSettingsLimits = TEST_LIMITS,
    var rule: (FieldUserSettings) -> List<FieldSettingViolation> = { emptyList() },
) : FieldSettingsValidator {
    override fun validate(settings: FieldUserSettings): List<FieldSettingViolation> = rule(settings)

    companion object {
        val TEST_LIMITS = FieldSettingsLimits(
            periodicRoundIntervalMinimumMs = 2_000,
            airTemperatureMinimumC = -40.0,
            airTemperatureMaximumC = 60.0,
            chirpDurationMinimumS = 0.005,
            chirpDurationMaximumS = 0.2,
            chirpBandUpperExclusiveHz = 24_000.0,
            chirpPeakMaximumDbfs = 0.0,
            phoneNameMaximumCharacters = 10,
        )
    }
}

/** Same contract as the DataStore store: validate the whole transformed value, save only when clean. */
class FakeFieldUserSettingsStore(initial: FieldUserSettings, private val validator: FieldSettingsValidator) : FieldUserSettingsStore {
    private val mutableSettings = MutableStateFlow(initial)
    override val settings: StateFlow<FieldUserSettings> = mutableSettings
    var updateCount = 0
        private set

    override suspend fun update(transform: (FieldUserSettings) -> FieldUserSettings): FieldSettingsUpdateResult {
        updateCount++
        val candidate = transform(mutableSettings.value)
        val violations = validator.validate(candidate)
        if (violations.isNotEmpty()) return FieldSettingsUpdateResult.Rejected(violations)
        mutableSettings.value = candidate
        return FieldSettingsUpdateResult.Applied(candidate)
    }
}

class FakeFieldModelStore(initial: List<FieldChainMemberModelState> = emptyList()) : FieldModelStore {
    val mutableMembers = MutableStateFlow(initial)
    override val members: StateFlow<List<FieldChainMemberModelState>> = mutableMembers
    val calls = mutableListOf<String>()

    override fun startDownload(memberId: String) { calls += "download:$memberId" }
    override fun cancelDownload(memberId: String) { calls += "cancel:$memberId" }
    override suspend fun delete(memberId: String) { calls += "delete:$memberId" }
    override fun resolvedFile(memberId: String, fileName: String): FieldResolvedModelFile? = null
}

object FieldSettingsTestFixtures {
    fun settings(
        chain: String = FakeClassifierChainEditor.DEFAULT_CHAIN,
        phoneName: String = "Pixel",
        categories: List<FieldReportableSoundCategory> = listOf(FieldReportableSoundCategory.BIRDS),
    ) = FieldUserSettings(
        session = FieldSessionPreferences(
            scheduleMode = FieldChirpScheduleMode.PERIODIC,
            periodicRoundIntervalMs = 10_000,
            scheduleLeadTimeMs = 1_000,
            slotDurationMs = 300,
            waveform = FieldChirpWaveformSpec(FieldChirpWaveformKind.UP_DOWN_HYPERBOLIC, 12_000.0, 18_000.0, 0.02),
            airTemperatureC = 20.0,
            classifierChainJson = chain,
            reportableSoundCategories = categories,
        ),
        device = FieldDevicePreferences(
            phoneName = phoneName,
            chirpPeakDbfs = -3.0,
            chirpOutputChannel = null,
            captureSourceWireName = null,
            allowModelDownloadOnMeteredNetwork = false,
            relayUrl = null,
            flagRegionallyUnusualSpecies = true,
            lastKnownLocation = null,
        ),
    )

    val hostValues = FieldHostSessionValues(
        scheduleMode = FieldChirpScheduleMode.SILENT_UNTIL_NEEDED,
        periodicRoundIntervalMs = 20_000,
        waveformKind = FieldChirpWaveformKind.LINEAR_FM,
        bandLowHz = 10_000.0,
        bandHighHz = 16_000.0,
        airTemperatureC = 5.0,
        classifierMembers = listOf(
            ClassifierChainMemberSummary("birdnet", null, switchedOn = true, enabled = true, minimumConfidence = 0.4, classifierModelId = 3u),
            ClassifierChainMemberSummary("yamnet", null, switchedOn = true, enabled = true, minimumConfidence = 0.25, classifierModelId = 4u),
            ClassifierChainMemberSummary("drone_head", "yamnet", switchedOn = true, enabled = true, minimumConfidence = 0.6, classifierModelId = 5u),
        ),
        reportableSoundCategories = listOf(FieldReportableSoundCategory.BIRDS, FieldReportableSoundCategory.DRONE),
    )
}
