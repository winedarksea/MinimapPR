package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.classifierModelIdsForSoundCategories
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.models.FieldModelMemberIds
import com.minimappr.field.models.totalBytesUsedOnDevice
import com.minimappr.field.settings.FieldSettingField
import com.minimappr.field.settings.FieldSettingsLimits
import com.minimappr.field.settings.FieldUserSettings

/** Screen-local state that is not a saved setting: drafts, expansions, inline problems. */
data class FieldSettingsLocalUiState(
    val phoneNameDraft: String? = null,
    val relayAddressDraft: String? = null,
    /** The typed values that could not be saved when the user wanted to leave; leaving again gives them up. */
    val draftsRefusedOnLeaving: FieldSettingsTextDrafts? = null,
    val chirpAdvancedExpanded: Boolean = false,
    val connectionAdvancedExpanded: Boolean = false,
    val problems: Map<FieldSettingsInlineProblemKey, String> = emptyMap(),
)

/** One snapshot of everything the screen depends on. */
data class FieldSettingsScreenInputs(
    val settings: FieldUserSettings,
    val modelMembers: List<FieldChainMemberModelState>,
    val authority: FieldSettingsSessionAuthority,
    val local: FieldSettingsLocalUiState,
)

/** Text typed but not saved. */
data class FieldSettingsTextDrafts(val phoneName: String?, val relayAddress: String?) {
    val isEmpty: Boolean get() = phoneName == null && relayAddress == null
}

fun FieldSettingsLocalUiState.textDrafts() = FieldSettingsTextDrafts(phoneNameDraft, relayAddressDraft)

/** Pure: inputs in, [FieldSettingsScreenState] out. */
class FieldSettingsScreenStateBuilder(
    private val limits: FieldSettingsLimits,
    private val chainEditor: ClassifierChainEditor,
    private val appVersionText: String,
    private val configuration: FieldSettingsScreenConfiguration = FieldSettingsScreenConfiguration(),
    private val libraryNotices: List<FieldBundledLibraryNotice> = FieldBundledLibraryNotices.all,
    /** Wall clock for the location age in the regional status line. */
    private val nowUtcMilliseconds: () -> Long = ::systemUtcMilliseconds,
) {
    private val thresholdRange = FieldSettingsSliderRange(
        configuration.confidenceThresholdMinimum,
        configuration.confidenceThresholdMaximum,
        configuration.confidenceThresholdStep,
    )

    fun build(inputs: FieldSettingsScreenInputs): FieldSettingsScreenState {
        val hostControlled = inputs.authority is FieldSettingsSessionAuthority.Host
        return FieldSettingsScreenState(
            phone = phoneSection(inputs),
            soundCategories = soundCategoriesSection(inputs),
            chirps = chirpsSection(inputs),
            connection = connectionSection(inputs),
            about = aboutSection(inputs),
            sessionSettingsAreHostControlled = hostControlled,
            notSavedOnLeaving = notSavedOnLeaving(inputs.local),
        )
    }

    /** Gone once the refused text is edited. */
    private fun notSavedOnLeaving(local: FieldSettingsLocalUiState): String? {
        if (local.draftsRefusedOnLeaving == null || local.draftsRefusedOnLeaving != local.textDrafts()) return null
        val reasonsByField = listOf(
            FieldSettingsUserFacingText.PHONE_NAME_LABEL to FieldSettingField.PHONE_NAME,
            FieldSettingsUserFacingText.RELAY_ADDRESS_SHORT_LABEL to FieldSettingField.RELAY_URL,
        ).mapNotNull { (label, field) -> local.problems[FieldSettingsInlineProblemKey.Setting(field)]?.let { label to it } }
        return FieldSettingsUserFacingText.notSavedOnLeaving(reasonsByField)
    }

    private fun phoneSection(inputs: FieldSettingsScreenInputs) = FieldSettingsPhoneSectionState(
        phoneNameText = inputs.local.phoneNameDraft ?: inputs.settings.device.phoneName,
        phoneNameMaximumCharacters = limits.phoneNameMaximumCharacters,
        phoneNameProblem = inputs.local.problems[FieldSettingsInlineProblemKey.Setting(FieldSettingField.PHONE_NAME)],
        flagRegionallyUnusualSpecies = inputs.settings.device.flagRegionallyUnusualSpecies,
        regionalStatusText = regionalStatusText(inputs),
    )

    private fun regionalStatusText(inputs: FieldSettingsScreenInputs): String {
        val device = inputs.settings.device
        val geomodelReady = inputs.modelMembers.firstOrNull { it.memberId == FieldModelMemberIds.BIRDNET_GEOMODEL }?.state is FieldModelFileState.Ready
        val fix = device.lastKnownLocation
        return when {
            !device.flagRegionallyUnusualSpecies -> FieldSettingsUserFacingText.REGIONAL_STATUS_OFF
            !geomodelReady -> FieldSettingsUserFacingText.REGIONAL_STATUS_NO_MODEL
            fix == null -> FieldSettingsUserFacingText.REGIONAL_STATUS_NO_LOCATION
            else -> FieldSettingsUserFacingText.regionalStatusUsingLocation(
                ageMinutes = ((nowUtcMilliseconds() - fix.utcTimeMilliseconds) / MILLISECONDS_PER_MINUTE).coerceAtLeast(0),
                approximate = fix.isApproximate,
            )
        }
    }

    private fun soundCategoriesSection(inputs: FieldSettingsScreenInputs): FieldSettingsSoundCategoriesSectionState {
        val authority = inputs.authority
        val hostValues = (authority as? FieldSettingsSessionAuthority.Host)?.hostValues
        val readOnly = authority is FieldSettingsSessionAuthority.Host
        val waitingForHost = authority is FieldSettingsSessionAuthority.Host && hostValues == null
        val totalBytesText = FieldByteSizeText.format(inputs.modelMembers.totalBytesUsedOnDevice())
        var chainProblem: String? = null
        val chainMembers: List<ClassifierChainMemberSummary> = when (authority) {
            is FieldSettingsSessionAuthority.Host -> hostValues?.classifierMembers.orEmpty()
            FieldSettingsSessionAuthority.ThisPhone, FieldSettingsSessionAuthority.ThisPhoneInSession ->
                when (val parsed = chainEditor.parseMembers(inputs.settings.session.classifierChainJson)) {
                    is ClassifierChainParseResult.Parsed -> parsed.members
                    is ClassifierChainParseResult.Invalid -> emptyList<ClassifierChainMemberSummary>().also {
                        chainProblem = FieldSettingsUserFacingText.chainUnreadable(parsed.detail)
                    }
                }
        }
        val selected = if (readOnly) hostValues?.reportableSoundCategories.orEmpty() else inputs.settings.session.reportableSoundCategories
        val modelStatesById = inputs.modelMembers.associateBy { it.memberId }
        // What runs is decided by the selected categories, not the chain's own switches (launch does the same).
        val runningModelIds = classifierModelIdsForSoundCategories(selected).toSet()
        // While waiting for the host nothing is listed: this phone's own selection would not apply.
        val categories = if (waitingForHost) emptyList() else FieldReportableSoundCategory.entries.map { category ->
            val neededModelIds = classifierModelIdsForSoundCategories(listOf(category)).toSet()
            FieldSettingsSoundCategoryRow(
                category = category,
                title = soundCategoryTitle(category),
                supportingText = soundCategorySupportingText(category),
                experimental = category in configuration.experimentalSoundCategories,
                switchedOn = category in selected,
                switchEditable = !readOnly,
                members = chainMembers
                    .filter { it.classifierModelId in neededModelIds }
                    .map { memberRow(it, modelStatesById[it.memberId], readOnly, inputs.local, runs = it.classifierModelId in runningModelIds) },
            )
        }
        return FieldSettingsSoundCategoriesSectionState(
            categories = categories,
            chainProblem = chainProblem,
            selectionProblem = inputs.local.problems[FieldSettingsInlineProblemKey.Setting(FieldSettingField.REPORTABLE_SOUND_CATEGORIES)],
            waitingForHostSettings = waitingForHost,
            readOnly = readOnly,
            editsApplyNextSession = authority is FieldSettingsSessionAuthority.ThisPhoneInSession,
            totalBytesUsedOnDeviceText = totalBytesText,
        )
    }

    private fun memberRow(
        member: ClassifierChainMemberSummary,
        modelState: FieldChainMemberModelState?,
        readOnly: Boolean,
        local: FieldSettingsLocalUiState,
        runs: Boolean,
    ) = FieldSettingsModelMemberRow(
        memberId = member.memberId,
        runsWithSelectedCategories = runs,
        displayName = modelState?.manifest?.displayName ?: member.memberId,
        minimumConfidence = member.minimumConfidence,
        thresholdRange = thresholdRange,
        thresholdEditable = !readOnly,
        sizeText = FieldModelStateLabels.sizeText(modelState),
        stateLabel = FieldModelStateLabels.stateLabel(modelState),
        sourceText = FieldModelStateLabels.sourceText(modelState),
        licence = modelState?.manifest?.licence,
        // Model files are per phone, so download/delete stay available in a joined session.
        availableActions = FieldModelStateLabels.availableActions(modelState),
        problem = local.problems[FieldSettingsInlineProblemKey.ChainMember(member.memberId)],
    )

    private fun chirpsSection(inputs: FieldSettingsScreenInputs): FieldSettingsChirpsSectionState {
        val authority = inputs.authority
        val own = inputs.settings.session
        val hostValues = (authority as? FieldSettingsSessionAuthority.Host)?.hostValues
        // While waiting for the host, own values only fill the record: the screen hides the
        // session-wide controls (waitingForHostSettings) rather than showing values that do not apply.
        return FieldSettingsChirpsSectionState(
            sessionValuesReadOnly = authority is FieldSettingsSessionAuthority.Host,
            sessionEditsApplyNextSession = authority is FieldSettingsSessionAuthority.ThisPhoneInSession,
            waitingForHostSettings = authority is FieldSettingsSessionAuthority.Host && hostValues == null,
            scheduleMode = hostValues?.scheduleMode ?: own.scheduleMode,
            periodicRoundIntervalMs = hostValues?.periodicRoundIntervalMs ?: own.periodicRoundIntervalMs,
            periodicRoundIntervalRangeMs = FieldSettingsSliderRange(
                limits.periodicRoundIntervalMinimumMs.toDouble(),
                configuration.periodicRoundIntervalSliderMaximumMs.toDouble(),
                configuration.periodicRoundIntervalSliderStepMs.toDouble(),
            ),
            chirpPeakDbfs = inputs.settings.device.chirpPeakDbfs,
            chirpPeakRangeDbfs = FieldSettingsSliderRange(
                configuration.chirpPeakSliderMinimumDbfs,
                limits.chirpPeakMaximumDbfs,
                configuration.chirpPeakSliderStepDbfs,
            ),
            airTemperatureC = hostValues?.airTemperatureC ?: own.airTemperatureC,
            airTemperatureRangeC = FieldSettingsSliderRange(
                limits.airTemperatureMinimumC,
                limits.airTemperatureMaximumC,
                configuration.airTemperatureSliderStepC,
            ),
            waveformKind = hostValues?.waveformKind ?: own.waveform.kind,
            bandLowHz = hostValues?.bandLowHz ?: own.waveform.bandLowHz,
            bandHighHz = hostValues?.bandHighHz ?: own.waveform.bandHighHz,
            // The band must sit strictly below the exclusive upper limit, so the slider stops one step short.
            bandRangeHz = FieldSettingsSliderRange(
                configuration.chirpBandSliderStepHz,
                limits.chirpBandUpperExclusiveHz - configuration.chirpBandSliderStepHz,
                configuration.chirpBandSliderStepHz,
            ),
            advancedExpanded = inputs.local.chirpAdvancedExpanded,
            problems = inputs.local.problems.filterKeys { it is FieldSettingsInlineProblemKey.Setting && it.field in CHIRP_FIELDS },
        )
    }

    private fun connectionSection(inputs: FieldSettingsScreenInputs) = FieldSettingsConnectionSectionState(
        relayAddressText = inputs.local.relayAddressDraft ?: inputs.settings.device.relayUrl.orEmpty(),
        allowModelDownloadOnMobileData = inputs.settings.device.allowModelDownloadOnMeteredNetwork,
        advancedExpanded = inputs.local.connectionAdvancedExpanded,
        relayAddressProblem = inputs.local.problems[FieldSettingsInlineProblemKey.Setting(FieldSettingField.RELAY_URL)],
    )

    private fun aboutSection(inputs: FieldSettingsScreenInputs) = FieldSettingsAboutSectionState(
        appVersionText = appVersionText,
        modelLicences = inputs.modelMembers.map { FieldSettingsModelLicenceRow(it.memberId, it.manifest.displayName, it.manifest.licence) },
        libraryNotices = libraryNotices,
    )

    private companion object {
        const val MILLISECONDS_PER_MINUTE = 60_000L
        val CHIRP_FIELDS = setOf(
            FieldSettingField.SCHEDULE_MODE,
            FieldSettingField.PERIODIC_ROUND_INTERVAL_MS,
            FieldSettingField.SCHEDULE_LEAD_TIME_MS,
            FieldSettingField.SLOT_DURATION_MS,
            FieldSettingField.WAVEFORM_BAND,
            FieldSettingField.WAVEFORM_DURATION,
            FieldSettingField.AIR_TEMPERATURE_C,
            FieldSettingField.CHIRP_PEAK_DBFS,
        )
    }
}

internal fun soundCategoryTitle(category: FieldReportableSoundCategory): String = when (category) {
    FieldReportableSoundCategory.BIRDS -> FieldSettingsUserFacingText.BIRDS_CATEGORY
    FieldReportableSoundCategory.DRONE -> FieldSettingsUserFacingText.DRONE_CATEGORY
    FieldReportableSoundCategory.GUNSHOT_EXPLOSION -> FieldSettingsUserFacingText.GUNSHOT_EXPLOSION_CATEGORY
}

private fun soundCategorySupportingText(category: FieldReportableSoundCategory): String = when (category) {
    FieldReportableSoundCategory.BIRDS -> FieldSettingsUserFacingText.BIRDS_CATEGORY_SUPPORTING
    FieldReportableSoundCategory.DRONE -> FieldSettingsUserFacingText.DRONE_CATEGORY_SUPPORTING
    FieldReportableSoundCategory.GUNSHOT_EXPLOSION -> FieldSettingsUserFacingText.GUNSHOT_EXPLOSION_CATEGORY_SUPPORTING
}

@OptIn(kotlin.time.ExperimentalTime::class)
private fun systemUtcMilliseconds(): Long = kotlin.time.Clock.System.now().toEpochMilliseconds()
