package com.minimappr.field.session

import com.minimappr.field.classify.FieldChainMemberClassifierStatus
import com.minimappr.field.classify.FieldClassifierAvailability
import com.minimappr.field.classify.FieldClassifierChainPlan
import com.minimappr.field.classify.FieldClassifierChainPlanSource
import com.minimappr.field.classify.FieldClassifierStatus
import com.minimappr.field.ffi.FieldSessionSettings
import com.minimappr.field.ffi.parseFieldPhoneClassifierChain
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileState

/**
 * `FieldDeviceSetup.can_classify`: true when at least one member this phone
 * would run has its model Ready ([availableModelIds], from
 * [availableClassifierModelIds]). Host and solo run their own enabled
 * members. A joiner runs whatever the host publishes minus its missing
 * models, which it cannot know before adoption, so any Ready model counts.
 */
fun classifierCanRunHere(role: SessionLaunchRole, chainJson: String, availableModelIds: List<UShort>): Boolean {
    if (role == SessionLaunchRole.JOIN) return availableModelIds.isNotEmpty()
    val enabledModelIds = parseFieldPhoneClassifierChain(chainJson).members.filter { it.enabled }.map { it.classifierModelId }
    return enabledModelIds.any { it in availableModelIds }
}

/**
 * Where the run's chain runtime reads its members.
 * - Solo: the launch chain (saved settings or script `models`), fixed for the run.
 * - Host and joiner: the session settings the device runs ([readSessionSettings]
 *   = `FieldMeshDevice.sessionSettings()`), so a joiner follows the host and
 *   later epochs apply; EMPTY (windows skipped) before a joiner adopts any.
 * The parsed plan is cached per settings value: the source is read once per
 * accepted window and parsing crosses the FFI.
 */
fun sessionClassifierChainPlanSource(
    role: SessionLaunchRole,
    launchChainJson: String,
    readSessionSettings: () -> FieldSessionSettings?,
): FieldClassifierChainPlanSource {
    if (role == SessionLaunchRole.SOLO_CAPTURE) return FieldClassifierChainPlanSource.fixed(FieldClassifierChainPlan.fromChainJson(launchChainJson))
    return SessionSettingsClassifierChainPlanSource(readSessionSettings)
}

private class SessionSettingsClassifierChainPlanSource(private val readSessionSettings: () -> FieldSessionSettings?) : FieldClassifierChainPlanSource {
    private var cachedSettings: FieldSessionSettings? = null
    private var cachedPlan: FieldClassifierChainPlan = FieldClassifierChainPlan.EMPTY

    // Called on the single classifier thread only, so the cache needs no lock.
    override fun currentPlan(): FieldClassifierChainPlan {
        val settings = readSessionSettings() ?: return FieldClassifierChainPlan.EMPTY
        if (settings != cachedSettings) {
            cachedPlan = FieldClassifierChainPlan.fromSessionSettings(settings)
            cachedSettings = settings
        }
        return cachedPlan
    }
}

/**
 * The fixed classifier status of a run that cannot classify: one
 * ModelMissing member per wanted member whose model is not Ready, naming
 * its files (`<member>/<file>`), so the Live chips and SESSION_PICTURE say
 * exactly what to fetch. Host and solo want their enabled members; a joiner
 * (whose host's members are unknown yet) wants every member. Model ids come
 * from [chainJson]'s registry, which lists every member whether on or off.
 */
fun modelMissingClassifierStatus(
    role: SessionLaunchRole,
    chainJson: String,
    memberStates: List<FieldChainMemberModelState>,
): FieldClassifierStatus {
    val chainMembers = parseFieldPhoneClassifierChain(chainJson).members
    val wantedChainMembers = if (role == SessionLaunchRole.JOIN) chainMembers else chainMembers.filter { it.enabled }
    val stateByMemberId = memberStates.associateBy { it.memberId }
    val missingMembers = wantedChainMembers.mapNotNull { chainMember ->
        val missingFiles = stateByMemberId[chainMember.memberId]?.files.orEmpty()
            .filter { it.state !is FieldModelFileState.Ready }
            .map { "${chainMember.memberId}/${it.manifestFile.fileName}" }
        if (missingFiles.isEmpty()) return@mapNotNull null
        FieldChainMemberClassifierStatus(chainMember.memberId, chainMember.classifierModelId, FieldClassifierAvailability.ModelMissing(missingFiles))
    }
    return FieldClassifierStatus(
        availability = FieldClassifierAvailability.ModelMissing(missingMembers.flatMap { (it.availability as FieldClassifierAvailability.ModelMissing).missingFilePaths }),
        members = missingMembers,
    )
}
