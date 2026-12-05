package com.minimappr.field.ui.settings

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
            models = modelsSection(inputs),
            chirps = chirpsSection(inputs),
            connection = connectionSection(inputs),
            about = aboutSection(inputs),
            sessionSettingsAreHostControlled = hostControlled,
        )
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

    private fun modelsSection(inputs: FieldSettingsScreenInputs): FieldSettingsModelsSectionState {
        val authority = inputs.authority
        val readOnly = authority is FieldSettingsSessionAuthority.Host
        val waitingForHost = authority is FieldSettingsSessionAuthority.Host && authority.hostValues == null
        val totalBytesText = FieldByteSizeText.format(inputs.modelMembers.totalBytesUsedOnDevice())
        val chainMembers: List<ClassifierChainMemberSummary>
        var chainProblem: String? = null
        when (authority) {
            is FieldSettingsSessionAuthority.Host -> chainMembers = authority.hostValues?.classifierMembers.orEmpty()
            FieldSettingsSessionAuthority.ThisPhone -> when (val parsed = chainEditor.parseMembers(inputs.settings.session.classifierChainJson)) {
                is ClassifierChainParseResult.Parsed -> chainMembers = parsed.members
                is ClassifierChainParseResult.Invalid -> {
                    chainMembers = emptyList()
                    chainProblem = FieldSettingsUserFacingText.chainUnreadable(parsed.detail)
                }
            }
        }
        val modelStatesById = inputs.modelMembers.associateBy { it.memberId }
        val groups = FieldSettingsModelGroups.group(chainMembers).map { group ->
            FieldSettingsModelGroupRow(
                groupId = group.root.memberId,
                title = configuration.modelGroupTitlesByRootMemberId[group.root.memberId]
                    ?: modelStatesById[group.root.memberId]?.manifest?.displayName
                    ?: group.root.memberId,
                switchedOn = group.members.all { it.switchedOn },
                switchEditable = !readOnly,
                members = group.members.map { memberRow(it, modelStatesById[it.memberId], readOnly, inputs.local) },
                problem = inputs.local.problems[FieldSettingsInlineProblemKey.ChainMember(group.root.memberId)],
            )
        }
        return FieldSettingsModelsSectionState(groups, chainProblem, waitingForHost, readOnly, totalBytesText)
    }

    private fun memberRow(
        member: ClassifierChainMemberSummary,
        modelState: FieldChainMemberModelState?,
        readOnly: Boolean,
        local: FieldSettingsLocalUiState,
    ) = FieldSettingsModelMemberRow(
        memberId = member.memberId,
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

/** Groups chain members into run member + its chain stages, keeping chain order. */
object FieldSettingsModelGroups {
    data class Group(val root: ClassifierChainMemberSummary, val members: List<ClassifierChainMemberSummary>)

    fun group(members: List<ClassifierChainMemberSummary>): List<Group> {
        val rootIds = members.filter { it.parentMemberId == null }.map { it.memberId }.toSet()
        val membersByRoot = linkedMapOf<String, MutableList<ClassifierChainMemberSummary>>()
        for (member in members) {
            // A stage whose parent is not a run member here stands alone rather than vanishing.
            val rootId = member.parentMemberId?.takeIf { it in rootIds } ?: member.memberId
            membersByRoot.getOrPut(rootId) { mutableListOf() }.add(member)
        }
        return membersByRoot.map { (rootId, groupMembers) -> Group(groupMembers.first { it.memberId == rootId }, groupMembers) }
    }

    fun memberIdsOfGroup(members: List<ClassifierChainMemberSummary>, groupId: String): List<String>? =
        group(members).firstOrNull { it.root.memberId == groupId }?.members?.map { it.memberId }
}

@OptIn(kotlin.time.ExperimentalTime::class)
private fun systemUtcMilliseconds(): Long = kotlin.time.Clock.System.now().toEpochMilliseconds()
