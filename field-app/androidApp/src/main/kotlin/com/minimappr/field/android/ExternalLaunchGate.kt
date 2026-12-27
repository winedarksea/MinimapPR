package com.minimappr.field.android

private const val IGNORED_LAUNCH_EXTRAS_MESSAGE = "launch extras ignored: this build takes no launch requests from outside"

/**
 * Decides whether extras that arrived with an intent may start listening, a
 * session or a recording. [FieldMainActivity] is exported (the launcher
 * needs that), so any app on the phone can send them. Only debug builds
 * accept them, for the laptop scripts and device tests, and
 * the build alone decides: nothing a caller sends can change [accepts].
 *
 * The app's own starts (buttons, saved state) never pass here: they carry a
 * [FieldLaunchRequest] straight to the service, which is not exported.
 */
internal class ExternalLaunchGate(
    private val accepts: Boolean = BuildConfig.DEBUG,
    private val logLine: (String) -> Unit,
) {
    /** [parse] is not called when refusing: a hostile bundle is not even unpacked. The log names no content. */
    fun <Extras : Any, Request : Any> admit(extras: Extras?, parse: (Extras) -> Request?): Request? {
        if (extras == null) return null
        if (accepts) return parse(extras)
        logLine(IGNORED_LAUNCH_EXTRAS_MESSAGE)
        return null
    }
}
