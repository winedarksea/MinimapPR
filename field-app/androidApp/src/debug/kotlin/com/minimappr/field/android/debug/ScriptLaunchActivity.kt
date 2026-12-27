package com.minimappr.field.android.debug

import android.content.Intent
import android.os.Bundle
import com.minimappr.field.android.FieldMainActivity
import com.minimappr.field.android.parseFieldLaunchRequest

/**
 * The app's screen as the laptop scripts open it: `am start` extras
 * (`FieldLaunchExtras`) start a run. Debug builds only, and the manifest
 * asks callers for DUMP, which `adb shell` holds and no installable app gets.
 *
 * A subclass, not a trampoline: a microphone service may only start while we
 * are visible, and a request handed on to the exported [FieldMainActivity]
 * could be imitated by any app. Here the system has checked the sender.
 */
class ScriptLaunchActivity : FieldMainActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // A recreated screen has its waiting start in the saved state.
        if (savedInstanceState == null) startRequestedRun(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        startRequestedRun(intent)
    }

    private fun startRequestedRun(intent: Intent) {
        parseFieldLaunchRequest(intent.extras, appConfiguration)?.let(::startUnattended)
    }
}
