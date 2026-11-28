package com.minimappr.field

import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.ui.Modifier
import androidx.compose.ui.window.ComposeUIViewController
import com.minimappr.field.ui.theme.FieldTheme
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

/**
 * Entry point for a future native iOS shell (Xcode project not included:
 * needs full Xcode). `FieldApp` needs `FieldAppServices` (a session-entry
 * coordinator plus settings and model stores), and none of those exist on
 * iOS yet (capture, NSD and the file-backed model store are Android/JVM
 * only), so this shows a placeholder until an iOS shell builds them.
 */
@Suppress("FunctionName", "unused")
fun MainViewController() = ComposeUIViewController {
    FieldTheme {
        Surface(modifier = Modifier.fillMaxSize()) {
            Text(IOS_SHELL_NOT_IMPLEMENTED_TEXT, modifier = Modifier.fieldScreenInsetsPadding())
        }
    }
}

private const val IOS_SHELL_NOT_IMPLEMENTED_TEXT = "MinimapPR Field is not available on iOS yet."
