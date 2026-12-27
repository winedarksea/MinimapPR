package com.minimappr.field.ui.settings

import com.minimappr.field.ffi.FieldReportableSoundCategory
import com.minimappr.field.ffi.classifierModelIdsForSoundCategories
import com.minimappr.field.models.FieldModelStore
import com.minimappr.field.settings.FieldSettingField
import com.minimappr.field.settings.FieldSettingViolation
import com.minimappr.field.settings.FieldSettingsUpdateResult
import com.minimappr.field.settings.FieldSettingsValidator
import com.minimappr.field.settings.FieldUserSettings
import com.minimappr.field.settings.FieldUserSettingsStore
import com.minimappr.field.settings.orderedSoundCategories
import com.minimappr.field.ui.start.relayAddressProblem
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/**
 * State holder for the Settings screen. Every edit goes through
 * [FieldUserSettingsStore.update], so the store's validator is the judge
 * of validity; a rejection writes nothing and its violations are shown inline
 * next to the control that caused them until the next accepted edit of it.
 *
 * Owns nothing Android: integration injects the K2 store, the K1 model store,
 * an R2-backed [ClassifierChainEditor] and the session authority.
 */
class FieldSettingsController(
    private val settingsStore: FieldUserSettingsStore,
    private val modelStore: FieldModelStore,
    private val chainEditor: ClassifierChainEditor,
    validator: FieldSettingsValidator,
    private val sessionAuthority: StateFlow<FieldSettingsSessionAuthority>,
    appVersionText: String,
    private val scope: CoroutineScope,
    configuration: FieldSettingsScreenConfiguration = FieldSettingsScreenConfiguration(),
) {
    private val phoneNameMaximumCharacters = validator.limits.phoneNameMaximumCharacters
    private val local = MutableStateFlow(FieldSettingsLocalUiState())
    private var hasLeft = false
    private val stateBuilder = FieldSettingsScreenStateBuilder(validator.limits, chainEditor, appVersionText, configuration)

    val state: StateFlow<FieldSettingsScreenState> =
        combine(settingsStore.settings, modelStore.members, sessionAuthority, local) { settings, models, authority, localState ->
            stateBuilder.build(FieldSettingsScreenInputs(settings, models, authority, localState))
        }.stateIn(scope, SharingStarted.Eagerly, stateBuilder.build(currentInputs()))

    fun onIntent(intent: FieldSettingsIntent) {
        if (intent.changesSessionWideSettings() && sessionAuthority.value is FieldSettingsSessionAuthority.Host) return
        when (intent) {
            is FieldSettingsIntent.EditPhoneName -> local.update { it.copy(phoneNameDraft = intent.text.take(phoneNameMaximumCharacters)) }
            FieldSettingsIntent.CommitPhoneName -> scope.launch { savePhoneName() }
            is FieldSettingsIntent.SetSoundCategoryEnabled -> setSoundCategoryEnabled(intent.category, intent.enabled)
            is FieldSettingsIntent.SetMemberMinimumConfidence -> saveChainEdit(intent.memberId) { chainJson ->
                chainEditor.setMemberMinimumConfidence(chainJson, intent.memberId, intent.minimumConfidence)
            }
            is FieldSettingsIntent.StartModelDownload -> modelStore.startDownload(intent.memberId)
            is FieldSettingsIntent.CancelModelDownload -> modelStore.cancelDownload(intent.memberId)
            is FieldSettingsIntent.DeleteModel -> scope.launch { modelStore.delete(intent.memberId) }
            is FieldSettingsIntent.SetScheduleMode -> saveSettingsEdit(FieldSettingField.SCHEDULE_MODE) {
                it.copy(session = it.session.copy(scheduleMode = intent.scheduleMode))
            }
            is FieldSettingsIntent.SetPeriodicRoundIntervalMs -> saveSettingsEdit(FieldSettingField.PERIODIC_ROUND_INTERVAL_MS) {
                it.copy(session = it.session.copy(periodicRoundIntervalMs = intent.intervalMs))
            }
            is FieldSettingsIntent.SetChirpPeakDbfs -> saveSettingsEdit(FieldSettingField.CHIRP_PEAK_DBFS) {
                it.copy(device = it.device.copy(chirpPeakDbfs = intent.peakDbfs))
            }
            is FieldSettingsIntent.SetAirTemperatureC -> saveSettingsEdit(FieldSettingField.AIR_TEMPERATURE_C) {
                it.copy(session = it.session.copy(airTemperatureC = intent.airTemperatureC))
            }
            is FieldSettingsIntent.SetChirpBand -> saveSettingsEdit(FieldSettingField.WAVEFORM_BAND) {
                it.copy(session = it.session.copy(waveform = it.session.waveform.copy(bandLowHz = intent.bandLowHz, bandHighHz = intent.bandHighHz)))
            }
            // No field of its own: a kind change can only break the band or duration checks.
            is FieldSettingsIntent.SetWaveformKind -> saveSettingsEdit(FieldSettingField.WAVEFORM_BAND, FieldSettingField.WAVEFORM_DURATION) {
                it.copy(session = it.session.copy(waveform = it.session.waveform.copy(kind = intent.waveformKind)))
            }
            is FieldSettingsIntent.SetChirpAdvancedExpanded -> local.update { it.copy(chirpAdvancedExpanded = intent.expanded) }
            is FieldSettingsIntent.EditRelayAddress -> local.update { it.copy(relayAddressDraft = intent.text) }
            FieldSettingsIntent.CommitRelayAddress -> scope.launch { saveRelayAddress() }
            is FieldSettingsIntent.SetFlagRegionallyUnusualSpecies -> saveSettingsEdit {
                it.copy(device = it.device.copy(flagRegionallyUnusualSpecies = intent.enabled))
            }
            is FieldSettingsIntent.SetAllowModelDownloadOnMobileData -> saveSettingsEdit {
                it.copy(device = it.device.copy(allowModelDownloadOnMeteredNetwork = intent.allowed))
            }
            is FieldSettingsIntent.SetConnectionAdvancedExpanded -> local.update { it.copy(connectionAdvancedExpanded = intent.expanded) }
        }
    }

    private fun currentInputs() = FieldSettingsScreenInputs(settingsStore.settings.value, modelStore.members.value, sessionAuthority.value, local.value)

    /**
     * Saves what was typed and then leaves. A value that cannot be saved
     * keeps the screen, with the reason; leaving again gives it up.
     */
    fun leave(onLeft: () -> Unit) {
        if (hasLeft) return
        val drafts = local.value.textDrafts()
        if (drafts.isEmpty || drafts == local.value.draftsRefusedOnLeaving) return finishLeaving(onLeft)
        scope.launch {
            savePhoneName()
            saveRelayAddress()
            local.update { it.copy(draftsRefusedOnLeaving = it.textDrafts().takeUnless(FieldSettingsTextDrafts::isEmpty)) }
            if (local.value.draftsRefusedOnLeaving == null) finishLeaving(onLeft)
        }
    }

    private fun finishLeaving(onLeft: () -> Unit) {
        // Two taps can both arrive before the screen is gone.
        if (hasLeft) return
        hasLeft = true
        onLeft()
    }

    private suspend fun savePhoneName() {
        val draft = local.value.phoneNameDraft ?: return
        val trimmedName = draft.trim()
        saveTypedText(FieldSettingField.PHONE_NAME, onApplied = { it.copy(phoneNameDraft = null) }) {
            it.copy(device = it.device.copy(phoneName = trimmedName))
        }
    }

    private suspend fun saveRelayAddress() {
        val draft = local.value.relayAddressDraft ?: return
        // Blank means "no relay", which the store holds as null (it rejects a blank string).
        val relayUrl = draft.trim().ifEmpty { null }
        // Judged here, not by the store: a bad address saved earlier must not block every other edit.
        relayUrl?.let(::relayAddressProblem)?.let { problem ->
            local.update { it.copy(problems = it.problems + (FieldSettingsInlineProblemKey.Setting(FieldSettingField.RELAY_URL) to problem)) }
            return
        }
        saveTypedText(FieldSettingField.RELAY_URL, onApplied = { it.copy(relayAddressDraft = null) }) {
            it.copy(device = it.device.copy(relayUrl = relayUrl))
        }
    }

    /**
     * Saves the selection and, in the same write, switches on exactly the
     * chain members it needs, so everything reading the saved chain (the
     * Start banner's download prompt) agrees. Launch derives the running
     * members from the categories again, so an older chain cannot disagree.
     */
    private fun setSoundCategoryEnabled(category: FieldReportableSoundCategory, enabled: Boolean) {
        val problemKey = FieldSettingsInlineProblemKey.Setting(FieldSettingField.REPORTABLE_SOUND_CATEGORIES)
        scope.launch {
            var editorRejection: String? = null
            val result = settingsStore.update { current ->
                val selected = current.session.reportableSoundCategories
                val categories = orderedSoundCategories(if (enabled) selected + category else selected - category)
                when (val edited = chainWithMembersFor(current.session.classifierChainJson, categories)) {
                    is ClassifierChainEditResult.Edited -> current.copy(
                        session = current.session.copy(reportableSoundCategories = categories, classifierChainJson = edited.chainJson),
                    )
                    is ClassifierChainEditResult.Rejected -> current.also { editorRejection = edited.detail }
                }
            }
            val rejectionDetail = editorRejection
            if (rejectionDetail != null) {
                local.update { it.copy(problems = it.problems + (problemKey to rejectionDetail)) }
                return@launch
            }
            applyResult(result, setOf(problemKey), onApplied = { it }) { FieldSettingsInlineProblemKey.Setting(it.field) }
        }
    }

    private fun chainWithMembersFor(chainJson: String, categories: List<FieldReportableSoundCategory>): ClassifierChainEditResult {
        val parsed = chainEditor.parseMembers(chainJson)
        if (parsed is ClassifierChainParseResult.Invalid) return ClassifierChainEditResult.Rejected(parsed.detail)
        val members = (parsed as ClassifierChainParseResult.Parsed).members
        val neededModelIds = classifierModelIdsForSoundCategories(categories).toSet()
        // Run members before their chain stages when switching on; stages first when switching off.
        val ordered = members.sortedBy { member -> (member.parentMemberId == null) != (member.classifierModelId in neededModelIds) }
        return ordered.fold<ClassifierChainMemberSummary, ClassifierChainEditResult>(ClassifierChainEditResult.Edited(chainJson)) { result, member ->
            when (result) {
                is ClassifierChainEditResult.Edited -> chainEditor.setMemberEnabled(result.chainJson, member.memberId, member.classifierModelId in neededModelIds)
                is ClassifierChainEditResult.Rejected -> result
            }
        }
    }

    /** Chain edits read the chain inside the store transform, so two quick edits never overwrite each other. */
    private fun saveChainEdit(problemMemberId: String, edit: (String) -> ClassifierChainEditResult) {
        val problemKey = FieldSettingsInlineProblemKey.ChainMember(problemMemberId)
        scope.launch {
            var editorRejection: String? = null
            val result = settingsStore.update { current ->
                when (val edited = edit(current.session.classifierChainJson)) {
                    is ClassifierChainEditResult.Edited -> current.copy(session = current.session.copy(classifierChainJson = edited.chainJson))
                    is ClassifierChainEditResult.Rejected -> current.also { editorRejection = edited.detail }
                }
            }
            val rejectionDetail = editorRejection
            if (rejectionDetail != null) {
                local.update { it.copy(problems = it.problems + (problemKey to rejectionDetail)) }
                return@launch
            }
            applyResult(result, setOf(problemKey), onApplied = { it }) { violation ->
                if (violation.field == FieldSettingField.CLASSIFIER_CHAIN_JSON) problemKey else FieldSettingsInlineProblemKey.Setting(violation.field)
            }
        }
    }

    private fun saveSettingsEdit(vararg editedFields: FieldSettingField, transform: (FieldUserSettings) -> FieldUserSettings) {
        val clearedKeys: Set<FieldSettingsInlineProblemKey> = editedFields.mapTo(mutableSetOf()) { FieldSettingsInlineProblemKey.Setting(it) }
        scope.launch {
            applyResult(settingsStore.update(transform), clearedKeys, onApplied = { it }) { FieldSettingsInlineProblemKey.Setting(it.field) }
        }
    }

    private suspend fun saveTypedText(
        field: FieldSettingField,
        onApplied: (FieldSettingsLocalUiState) -> FieldSettingsLocalUiState,
        transform: (FieldUserSettings) -> FieldUserSettings,
    ) = applyResult(settingsStore.update(transform), setOf(FieldSettingsInlineProblemKey.Setting(field)), onApplied) { FieldSettingsInlineProblemKey.Setting(it.field) }

    private fun applyResult(
        result: FieldSettingsUpdateResult,
        clearedKeys: Set<FieldSettingsInlineProblemKey>,
        onApplied: (FieldSettingsLocalUiState) -> FieldSettingsLocalUiState,
        problemKeyFor: (FieldSettingViolation) -> FieldSettingsInlineProblemKey,
    ) {
        when (result) {
            is FieldSettingsUpdateResult.Applied -> local.update { onApplied(it.copy(problems = it.problems - clearedKeys)) }
            is FieldSettingsUpdateResult.Rejected -> local.update { current ->
                current.copy(problems = current.problems - clearedKeys + result.violations.associate { problemKeyFor(it) to it.detail })
            }
        }
    }
}

/** Session-wide intents: blocked while the host controls them. Device-only ones (name, volume, models, connection) never are. */
internal fun FieldSettingsIntent.changesSessionWideSettings(): Boolean = when (this) {
    is FieldSettingsIntent.SetSoundCategoryEnabled,
    is FieldSettingsIntent.SetMemberMinimumConfidence,
    is FieldSettingsIntent.SetScheduleMode,
    is FieldSettingsIntent.SetPeriodicRoundIntervalMs,
    is FieldSettingsIntent.SetAirTemperatureC,
    is FieldSettingsIntent.SetChirpBand,
    is FieldSettingsIntent.SetWaveformKind,
    -> true
    else -> false
}
