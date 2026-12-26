package com.minimappr.field.ui

import com.minimappr.field.heard.HeardSessionKeeper
import com.minimappr.field.models.FieldModelStore
import com.minimappr.field.permissions.FieldPermissionFlow
import com.minimappr.field.permissions.NoRuntimePermissionsPlatform
import com.minimappr.field.session.entry.SessionEntryCoordinator
import com.minimappr.field.settings.FieldSettingsValidator
import com.minimappr.field.settings.FieldUserSettingsStore
import com.minimappr.field.ui.heard.FieldClockText
import com.minimappr.field.ui.heard.UtcClockText
import com.minimappr.field.ui.settings.ClassifierChainEditor

/**
 * Long-lived services the shell builds once per process and hands to
 * [FieldApp]. Contract between the shell (builds it) and the shared UI
 * (consumes it), so neither reaches into the other's implementation.
 */
class FieldAppServices(
    val sessionEntry: SessionEntryCoordinator,
    val settingsStore: FieldUserSettingsStore,
    val modelStore: FieldModelStore,
    /** The same validator [settingsStore] uses; Settings draws slider ranges from its limits. */
    val settingsValidator: FieldSettingsValidator,
    val classifierChainEditor: ClassifierChainEditor,
    val appVersionText: String,
    /** Runtime permissions; the default never asks (platforms and tests without them). */
    val permissions: FieldPermissionFlow = FieldPermissionFlow(NoRuntimePermissionsPlatform),
    /** The finished run whose "Heard this session" list is still to be read; the service fills it. */
    val heardSessions: HeardSessionKeeper = HeardSessionKeeper(),
    val clockText: FieldClockText = UtcClockText,
)
