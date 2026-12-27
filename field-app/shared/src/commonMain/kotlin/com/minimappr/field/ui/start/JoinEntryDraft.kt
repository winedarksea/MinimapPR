package com.minimappr.field.ui.start

import androidx.compose.runtime.saveable.Saver
import androidx.compose.runtime.saveable.listSaver

/**
 * What was typed on Join. Held above the routes: Join leaves composition
 * for relay setup, a permission prompt or a failed start, and its own
 * `rememberSaveable` values would be lost with it.
 */
data class JoinEntryDraft(val typedCode: String = "", val typedAddress: String = "", val advancedIsShown: Boolean = false) {
    companion object {
        val Saver: Saver<JoinEntryDraft, Any> = listSaver(
            save = { listOf(it.typedCode, it.typedAddress, it.advancedIsShown) },
            restore = { JoinEntryDraft(it[0] as String, it[1] as String, it[2] as Boolean) },
        )
    }
}
