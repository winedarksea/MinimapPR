package com.minimappr.field.ui

/**
 * Home readiness card: what a first run needs before Host / Join / Listen
 * solo works. Filled by the platform shell (permissions, model files, Wi-Fi,
 * this phone's address for a typed join on the other phone).
 */
data class FieldReadiness(
    val recordAudioGranted: Boolean = false,
    val notificationsGranted: Boolean = false,
    /** Null where the platform has no local-network permission (before Android 17). */
    val localNetworkGranted: Boolean? = null,
    /** `FieldClassifierAvailability.wireName` from a file check (the model is not loaded here). */
    val classifierModelState: String = "unknown",
    /** Model and labels files present (not ModelMissing): this phone classifies and joins the rota. */
    val classifierModelPresent: Boolean = false,
    val classifierModelDirectory: String? = null,
    val wifiConnected: Boolean = false,
    /** "ip:port" strings to type on the other phone (one per usable IPv4 interface). */
    val joinAddresses: List<String> = emptyList(),
)
