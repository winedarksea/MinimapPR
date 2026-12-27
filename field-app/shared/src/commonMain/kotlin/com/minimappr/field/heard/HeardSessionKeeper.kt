package com.minimappr.field.heard

import kotlinx.atomicfu.locks.SynchronizedObject
import kotlinx.atomicfu.locks.synchronized
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/** Where the last run's text waits for the app to be opened again. */
interface HeardSessionStore {
    /** Null when nothing is saved. */
    fun load(): String?
    fun save(text: String)
    fun clear()
}

/** Keeps nothing past the process (tests, and platforms without a file for it). */
object NoHeardSessionStore : HeardSessionStore {
    override fun load(): String? = null
    override fun save(text: String) = Unit
    override fun clear() = Unit
}

/**
 * The one finished run whose list still has to be read. It is saved because
 * Android may end the process between a Stop from the notification and the
 * next time the app is opened. A new run or [dismiss] removes it, file
 * included, so there is never more than one and none reaches the next run.
 *
 * A store that fails costs only the list after a process end; [reportFailure] says so.
 */
class HeardSessionKeeper(
    private val store: HeardSessionStore = NoHeardSessionStore,
    private val reportFailure: (String) -> Unit = {},
) {
    private val lock = SynchronizedObject()
    private val mutableUnread = MutableStateFlow<HeardSession?>(null)
    private var runHasStarted = false

    val unread: StateFlow<HeardSession?> = mutableUnread.asStateFlow()

    /** Reads what an earlier process left. Does nothing once a run has started: that text is older. */
    fun restore() = synchronized(lock) {
        if (runHasStarted || mutableUnread.value != null) return@synchronized
        val savedText = attempt("read") { store.load() } ?: return@synchronized
        runCatching { HeardSessionCodec.decode(savedText) }
            .onSuccess { mutableUnread.value = it }
            .onFailure { failure ->
                reportFailure("heard-session decode failed: $failure")
                // Broken content fails again at every start. A failed read or a newer build's file may work next time.
                if (failure is IllegalArgumentException) forget()
            }
        Unit
    }

    fun onRunStarted() = synchronized(lock) {
        runHasStarted = true
        forget()
    }

    fun onRunEnded(heard: HeardSession) = synchronized(lock) {
        mutableUnread.value = heard
        attempt("save") { store.save(HeardSessionCodec.encode(heard)) }
        Unit
    }

    fun dismiss() = synchronized(lock) { forget() }

    private fun forget() {
        mutableUnread.value = null
        attempt("clear") { store.clear() }
    }

    private fun <T> attempt(what: String, block: () -> T): T? =
        runCatching(block).onFailure { reportFailure("heard-session $what failed: $it") }.getOrNull()
}
