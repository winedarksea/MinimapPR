package com.minimappr.field.permissions

/** An Android whose user answers with [answer]; keeps the real "rationale" behaviour, two refusals being final. */
class FakeFieldPermissionPlatform(private val deviceSdk: Int = 36, private val targetSdk: Int = 36) : FieldPermissionPlatform {
    val granted = mutableSetOf<FieldRuntimePermission>()
    val refusals = mutableMapOf<FieldRuntimePermission, Int>()
    val dialogs = mutableListOf<FieldRuntimePermission>()
    val settingsOpened = mutableListOf<FieldRuntimePermission>()
    val memory = mutableMapOf<FieldRuntimePermission, FieldPermissionMemory>()

    override fun read(permission: FieldRuntimePermission) = FieldPermissionReading(
        existsOnThisAndroid = runtimePermissionExists(permission, deviceSdk, targetSdk),
        granted = permission in granted,
        androidSuggestsExplaining = permission !in granted && refusals[permission] == 1,
    )

    override fun loadMemory(permission: FieldRuntimePermission) = memory[permission] ?: FieldPermissionMemory()
    override fun saveMemory(permission: FieldRuntimePermission, memory: FieldPermissionMemory) {
        this.memory[permission] = memory
    }

    override fun showSystemDialog(permission: FieldRuntimePermission) {
        dialogs += permission
    }

    override fun openSystemSettings(permission: FieldRuntimePermission) {
        settingsOpened += permission
    }

    fun allow(flow: FieldPermissionFlow, permission: FieldRuntimePermission) {
        granted += permission
        refusals.remove(permission)
        flow.onSystemAnswer(mapOf(permission to true))
    }

    fun refuse(flow: FieldPermissionFlow, permission: FieldRuntimePermission) {
        refusals[permission] = (refusals[permission] ?: 0) + 1
        flow.onSystemAnswer(mapOf(permission to false))
    }

    /** Back or a tap outside: refused, but Android keeps no refusal. */
    fun swipeAway(flow: FieldPermissionFlow, permission: FieldRuntimePermission) = flow.onSystemAnswer(mapOf(permission to false))
}
