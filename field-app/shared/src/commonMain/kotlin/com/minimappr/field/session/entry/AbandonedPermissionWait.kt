package com.minimappr.field.session.entry

/**
 * The state for a newly created screen. The entry state outlives the
 * activity; when the one that was asking for permissions is gone
 * ([aStartIsWaiting] false), nobody is left to answer and "Waiting for
 * permissions" would stay up until Cancel.
 */
fun SessionEntryState.withoutAbandonedPermissionWait(aStartIsWaiting: Boolean): SessionEntryState {
    val waitsForPermissions = this is SessionEntryState.Preparing && step == SessionEntryPreparationStep.REQUESTING_PERMISSIONS
    return if (waitsForPermissions && !aStartIsWaiting) SessionEntryState.Idle else this
}
