package com.minimappr.field.ui.start

/**
 * Screens the user navigates to. Session-driven screens (Preparing, Failed,
 * Live) are not routes: they follow `SessionEntryState` / the service, see
 * [resolveFieldAppScreen]. Enum names are the saved-state keys, so renaming
 * one only drops a saved stack back to [START].
 */
enum class FieldAppRoute {
    START,
    JOIN,
    HOST,

    /** The relay address, from Host or Join; back returns there. */
    RELAY_SETUP,
    SETTINGS,

    /** The sounds to report, on their own; back returns to Start. */
    SOUND_CHOICE,

    /** Settings > About > Developer tools > Chirp lab (the legacy developer tabs, opened on Chirp lab). */
    DEVELOPER_CHIRP_LAB,

    /** Settings > About > Developer tools > Sync status (the legacy developer tabs, opened on Session). */
    DEVELOPER_SYNC_STATUS,
    ;

    /** Join / Host (and relay setup on top of them) and Start's sounds only make sense before a run; they are dropped once one starts. */
    val isSessionEntryChoice: Boolean get() = this == JOIN || this == HOST || this == RELAY_SETUP || this == SOUND_CHOICE
}

/**
 * The app's back stack: never empty, [START] at the bottom. Immutable so the
 * Compose state holding it changes only by replacement. No navigation
 * library: eight routes and one root do not need one.
 */
data class FieldAppRouteStack(val routes: List<FieldAppRoute> = listOf(FieldAppRoute.START)) {
    init {
        require(routes.firstOrNull() == FieldAppRoute.START) { "route stack must start at START: $routes" }
    }

    val top: FieldAppRoute get() = routes.last()

    val canPop: Boolean get() = routes.size > 1

    /** Pushing the route already on top is a no-op (a double tap must not need two backs). */
    fun push(route: FieldAppRoute): FieldAppRouteStack =
        if (route == top || route == FieldAppRoute.START) this else copy(routes = routes + route)

    /** Null at the root: the platform should handle back (leave the app). */
    fun pop(): FieldAppRouteStack? = if (canPop) copy(routes = routes.dropLast(1)) else null

    /** A run started: Join / Host are behind it now, so stopping returns to Start (Settings stays if open). */
    fun afterRunStarted(): FieldAppRouteStack = copy(routes = routes.filterNot { it.isSessionEntryChoice })

    /** Route names joined by [SAVED_STATE_SEPARATOR]: a plain String is saveable on every platform. */
    fun toSavedState(): String = routes.joinToString(SAVED_STATE_SEPARATOR) { it.name }

    companion object {
        private const val SAVED_STATE_SEPARATOR = ","

        /** A saved stack from another build (unknown route name, or not rooted at Start) restores as Start only. */
        fun fromSavedState(savedState: String): FieldAppRouteStack {
            val routes = savedState.split(SAVED_STATE_SEPARATOR).map { name ->
                FieldAppRoute.entries.firstOrNull { it.name == name } ?: return FieldAppRouteStack()
            }
            return if (routes.firstOrNull() == FieldAppRoute.START) FieldAppRouteStack(routes) else FieldAppRouteStack()
        }
    }
}
