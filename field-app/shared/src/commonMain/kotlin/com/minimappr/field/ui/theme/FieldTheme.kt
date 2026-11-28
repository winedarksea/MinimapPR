package com.minimappr.field.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier

private val LocalFieldStatusPalette = staticCompositionLocalOf { FieldLightStatusPalette }

/**
 * App-wide theme. Wrap the root once (`FieldTheme { FieldApp(...) }`); every
 * screen then reads `MaterialTheme.*` plus [FieldTheme.statusPalette].
 *
 * Edge to edge: the theme draws behind the system bars and consumes no
 * insets. Each screen applies [fieldScreenInsetsPadding] (or a Scaffold's
 * content padding) itself, so a full-bleed scene can still run under the bars.
 * The Android side keeps the bars transparent with icon colour following
 * [darkTheme] (see the progress note for the activity's `enableEdgeToEdge`).
 */
@Composable
fun FieldTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    val statusPalette = if (darkTheme) FieldDarkStatusPalette else FieldLightStatusPalette
    CompositionLocalProvider(LocalFieldStatusPalette provides statusPalette) {
        MaterialTheme(
            colorScheme = if (darkTheme) FieldDarkColorScheme else FieldLightColorScheme,
            typography = FieldTypography,
            shapes = FieldShapes,
            content = content,
        )
    }
}

/** Accessors for the field-specific tokens that Material 3 has no slot for. */
object FieldTheme {
    val statusPalette: FieldStatusPalette
        @Composable @ReadOnlyComposable
        get() = LocalFieldStatusPalette.current
}

/** Screen content padding: safe-drawing insets (bars, cutout, IME) plus the screen gutter. */
fun Modifier.fieldScreenInsetsPadding(): Modifier =
    safeDrawingPadding().padding(horizontal = FieldSpacing.screenGutter)
