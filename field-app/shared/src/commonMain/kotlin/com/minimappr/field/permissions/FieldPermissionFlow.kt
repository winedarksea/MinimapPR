package com.minimappr.field.permissions

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/** The platform calls [FieldPermissionFlow] needs. Implementations decide nothing. */
interface FieldPermissionPlatform {
    fun read(permission: FieldRuntimePermission): FieldPermissionReading
    fun loadMemory(permission: FieldRuntimePermission): FieldPermissionMemory
    fun saveMemory(permission: FieldRuntimePermission, memory: FieldPermissionMemory)

    /** The answer comes back through [FieldPermissionFlow.onSystemAnswer]. */
    fun showSystemDialog(permission: FieldRuntimePermission)
    fun openSystemSettings(permission: FieldRuntimePermission)
}

/** Platforms (and UI tests) without runtime permissions: nothing is ever asked. */
object NoRuntimePermissionsPlatform : FieldPermissionPlatform {
    override fun read(permission: FieldRuntimePermission) =
        FieldPermissionReading(existsOnThisAndroid = false, granted = true, androidSuggestsExplaining = false)
    override fun loadMemory(permission: FieldRuntimePermission) = FieldPermissionMemory()
    override fun saveMemory(permission: FieldRuntimePermission, memory: FieldPermissionMemory) = Unit
    override fun showSystemDialog(permission: FieldRuntimePermission) = Unit
    override fun openSystemSettings(permission: FieldRuntimePermission) = Unit
}

data class FieldPermissionFlowState(
    val standings: Map<FieldRuntimePermission, FieldPermissionStanding>,
    /** The permission a waiting start needs explained (or was refused); null when no start waits on the user. */
    val entryPrompt: FieldRuntimePermission? = null,
    /** Optional permissions the user answered "Not now" to. */
    val declinedOffers: Set<FieldRuntimePermission> = emptySet(),
    /** False for a run a script started. */
    val runIsAttended: Boolean = true,
) {
    fun standingOf(permission: FieldRuntimePermission): FieldPermissionStanding = standings.getValue(permission)
}

/**
 * Which permission is asked when, and what follows each answer. A start
 * ([beginEntry]) explains and asks its required permissions one at a time;
 * optional ones ([askForOptional]) never hold a start back. Main thread
 * only. The shell keeps the waiting launch itself and starts it on
 * [onEntryPermitted], so a rotation only needs [restoreEntry].
 */
class FieldPermissionFlow(
    private val platform: FieldPermissionPlatform,
    runIsAttended: Boolean = true,
    private val onEntryPermitted: () -> Unit = {},
    /** An unattended start was refused (an attended one stays on its prompt). */
    private val onUnattendedEntryRefused: (FieldRuntimePermission) -> Unit = {},
    /** After every answer and return to the app: a running service may be able to use more now. */
    private val onStandingsRefreshed: () -> Unit = {},
) {
    private val mutableState = MutableStateFlow(readState(FieldPermissionFlowState(emptyMap(), runIsAttended = runIsAttended)))
    val state: StateFlow<FieldPermissionFlowState> = mutableState.asStateFlow()

    /** Null when no start is waiting. */
    private var requiredByWaitingEntry: List<FieldRuntimePermission>? = null
    private var sentToSystemSettingsFor: FieldRuntimePermission? = null

    val entryIsWaiting: Boolean get() = requiredByWaitingEntry != null

    fun beginEntry(required: List<FieldRuntimePermission>, attended: Boolean) {
        requiredByWaitingEntry = required
        mutableState.value = readState(mutableState.value.copy(runIsAttended = attended, entryPrompt = null))
        val missing = firstMissing() ?: return completeEntry()
        // Unattended: straight to the dialog; an explanation would be one more thing nobody taps.
        if (attended) showEntryPrompt(missing) else platform.showSystemDialog(missing)
    }

    /**
     * After the activity was recreated with a start still waiting. Never
     * opens a dialog (one may still be up, and its answer reaches
     * [onSystemAnswer]) and never starts the run: [onReturnToApp] does, once
     * the activity is visible.
     */
    fun restoreEntry(required: List<FieldRuntimePermission>) {
        requiredByWaitingEntry = required
        firstMissing()?.let(::showEntryPrompt)
    }

    /** Continue / Try again on the entry prompt. */
    fun confirmEntryPrompt() {
        state.value.entryPrompt?.let(platform::showSystemDialog)
    }

    fun cancelEntry() {
        requiredByWaitingEntry = null
        mutableState.value = mutableState.value.copy(entryPrompt = null)
    }

    /** [answers] is empty when Android dropped the request (a dialog was already up): that is no refusal. */
    fun onSystemAnswer(answers: Map<FieldRuntimePermission, Boolean>) {
        answers.filterValues { granted -> !granted }.keys.forEach { refused ->
            platform.saveMemory(refused, platform.loadMemory(refused).copy(refusedBefore = true))
        }
        refresh()
        val missing = if (entryIsWaiting) firstMissing() else null
        when {
            !entryIsWaiting -> Unit
            missing == null -> completeEntry()
            else -> {
                if (answers[missing] == false && !state.value.runIsAttended) onUnattendedEntryRefused(missing)
                showEntryPrompt(missing)
            }
        }
        onStandingsRefreshed()
    }

    /** The app is in front again, possibly with something changed in Android's settings. */
    fun onReturnToApp() {
        sentToSystemSettingsFor?.let { permission ->
            sentToSystemSettingsFor = null
            if (!platform.read(permission).granted) {
                platform.saveMemory(permission, platform.loadMemory(permission).afterReturningFromSystemSettingsStillRefused())
            }
        }
        refresh()
        if (entryIsWaiting) {
            val missing = firstMissing()
            if (missing == null) completeEntry() else if (state.value.entryPrompt != null) showEntryPrompt(missing)
        }
        onStandingsRefreshed()
    }

    fun openSystemSettings(permission: FieldRuntimePermission) {
        sentToSystemSettingsFor = permission
        platform.openSystemSettings(permission)
    }

    /** "Allow" on an optional permission's card or Settings row. */
    fun askForOptional(permission: FieldRuntimePermission) {
        val standing = state.value.standingOf(permission)
        when {
            standing.isUsable -> Unit
            standing.askingAgainCanHelp -> platform.showSystemDialog(permission)
            else -> openSystemSettings(permission)
        }
    }

    /** A feature that needs [permission] was just switched on. An earlier refusal is not questioned again. */
    fun askBecauseFeatureWasSwitchedOn(permission: FieldRuntimePermission) {
        if (state.value.standingOf(permission) == FieldPermissionStanding.NOT_ASKED) platform.showSystemDialog(permission)
    }

    /** "Not now": remembered across starts. */
    fun declineOffer(permission: FieldRuntimePermission) {
        platform.saveMemory(permission, platform.loadMemory(permission).copy(offerDeclined = true))
        refresh()
    }

    private fun firstMissing(): FieldRuntimePermission? = requiredByWaitingEntry?.firstOrNull { !state.value.standingOf(it).isUsable }

    private fun showEntryPrompt(permission: FieldRuntimePermission) {
        mutableState.value = mutableState.value.copy(entryPrompt = permission)
    }

    private fun completeEntry() {
        cancelEntry()
        onEntryPermitted()
    }

    private fun refresh() {
        mutableState.value = readState(mutableState.value)
    }

    private fun readState(previous: FieldPermissionFlowState): FieldPermissionFlowState {
        val declined = mutableSetOf<FieldRuntimePermission>()
        val standings = FieldRuntimePermission.entries.associateWith { permission ->
            val reading = platform.read(permission)
            val remembered = platform.loadMemory(permission)
            val memory = remembered.afterReading(reading)
            if (memory != remembered) platform.saveMemory(permission, memory)
            if (memory.offerDeclined) declined += permission
            fieldPermissionStanding(reading, memory)
        }
        return previous.copy(standings = standings, declinedOffers = declined)
    }
}
