package com.minimappr.field.session.entry

/** What preparation is doing, so the Start flow can show progress instead of a spinner. */
enum class SessionEntryPreparationStep(val wireName: String) {
    REQUESTING_PERMISSIONS("requesting_permissions"),
    CHECKING_NETWORK("checking_network"),
    OPENING_LOCAL_SERVER("opening_local_server"),
    REGISTERING_WITH_RELAY("registering_with_relay"),
    ISSUING_JOIN_CODE("issuing_join_code"),
    SEARCHING_FOR_HOST("searching_for_host"),
    RESOLVING_JOIN_CODE("resolving_join_code"),
    EXCHANGING_JOIN_CODE_KEYS("exchanging_join_code_keys"),
    CONNECTING_TO_HOST("connecting_to_host"),
    STARTING_AUDIO("starting_audio"),
}

/**
 * The session entry lifecycle the Start flow, the Invite card and the
 * `SESSION_ENTRY` dumpsys line all read. `wireName` is the snake_case
 * `state` value the bench scripts expect.
 */
sealed interface SessionEntryState {
    val wireName: String

    /** The transport in use or being set up; null when idle, solo or not yet known. */
    val transport: SessionTransportKind?

    data object Idle : SessionEntryState {
        override val wireName = "idle"
        override val transport: SessionTransportKind? = null
    }

    data class Preparing(
        val step: SessionEntryPreparationStep,
        override val transport: SessionTransportKind? = null,
    ) : SessionEntryState {
        override val wireName get() = "preparing"
    }

    data class HostingWifi(
        /** `ip:port` strings a joiner can type (Advanced) when NSD is blocked. */
        val joinAddresses: List<String>,
        /** Host included. */
        val memberCount: Int,
    ) : SessionEntryState {
        override val wireName get() = "hosting_wifi"
        override val transport get() = SessionTransportKind.LOCAL_WIFI
    }

    data class HostingCellular(
        val joinCode: HostJoinCodeDisplay,
        /** Host included. */
        val memberCount: Int,
        val relayConnected: Boolean,
    ) : SessionEntryState {
        override val wireName get() = "hosting_cellular"
        override val transport get() = SessionTransportKind.CLOUD_RELAY
    }

    data class Joined(
        override val transport: SessionTransportKind,
        /** Null until the host's member record (display name) arrives. */
        val hostDisplayName: String?,
    ) : SessionEntryState {
        override val wireName get() = "joined"
    }

    data class Failed(
        val reason: SessionEntryFailure,
        override val transport: SessionTransportKind? = null,
    ) : SessionEntryState {
        override val wireName get() = "failed"
    }
}
