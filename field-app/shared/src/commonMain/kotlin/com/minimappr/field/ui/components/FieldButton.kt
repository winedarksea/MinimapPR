package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonColors
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.takeOrElse
import androidx.compose.ui.text.style.TextAlign
import com.minimappr.field.ui.theme.FieldCornerRadius
import com.minimappr.field.ui.theme.FieldSpacing

/** What a button is for. The look follows from this alone, so the same kind of action looks the same on every screen. */
enum class FieldButtonRole {
    /** The one thing a screen is for: at most one on it. */
    MAIN,
    /** Another way on, or a step beside the main one. */
    SECONDARY,
    /** Opens or closes detail, or puts something off. */
    MINOR,
    /** Ends listening. Red wherever it is, and used for nothing else. */
    STOP,
    /** Removes something that has to be fetched again. */
    DESTRUCTIVE,
}

/** Fill and text of a button; a transparent fill is the surface it lies on. */
internal data class FieldButtonColors(val container: Color, val content: Color)

internal fun FieldButtonRole.colorsIn(scheme: ColorScheme): FieldButtonColors = when (this) {
    FieldButtonRole.MAIN -> FieldButtonColors(scheme.primary, scheme.onPrimary)
    FieldButtonRole.SECONDARY -> FieldButtonColors(scheme.secondaryContainer, scheme.onSecondaryContainer)
    FieldButtonRole.MINOR -> FieldButtonColors(Color.Transparent, scheme.primary)
    FieldButtonRole.STOP -> FieldButtonColors(scheme.error, scheme.onError)
    FieldButtonRole.DESTRUCTIVE -> FieldButtonColors(scheme.errorContainer, scheme.onErrorContainer)
}

private val FieldButtonShape = RoundedCornerShape(FieldCornerRadius.large)
private val FilledButtonPadding = PaddingValues(horizontal = FieldSpacing.extraLarge, vertical = FieldSpacing.small)
private val MinorButtonSidePadding = FieldSpacing.medium
private val MinorButtonPadding = PaddingValues(horizontal = MinorButtonSidePadding, vertical = FieldSpacing.small)

/** Lines up a MINOR button's text, not the empty rim of its touch target, with what is above and below. */
fun Modifier.minorButtonTextAtStart(): Modifier = offset(x = -MinorButtonSidePadding)

/**
 * Every button of the app. [contentColor] is for a MINOR one on a coloured
 * surface, whose text must be that surface's own; the others bring their fill.
 */
@Composable
fun FieldButton(
    label: String,
    role: FieldButtonRole,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    contentColor: Color = Color.Unspecified,
) = FieldButton(role, onClick, modifier, enabled, contentColor) { Text(label, textAlign = TextAlign.Center) }

/** For a button that holds more than a label. */
@Composable
fun FieldButton(
    role: FieldButtonRole,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    contentColor: Color = Color.Unspecified,
    content: @Composable RowScope.() -> Unit,
) {
    val colors = role.colorsIn(MaterialTheme.colorScheme)
    Button(
        onClick = onClick,
        modifier = modifier.heightIn(min = FieldSpacing.minimumTouchTarget),
        enabled = enabled,
        shape = FieldButtonShape,
        colors = materialColors(role, colors.copy(content = contentColor.takeOrElse { colors.content })),
        contentPadding = if (role == FieldButtonRole.MINOR) MinorButtonPadding else FilledButtonPadding,
        content = content,
    )
}

@Composable
private fun materialColors(role: FieldButtonRole, colors: FieldButtonColors): ButtonColors =
    if (role == FieldButtonRole.MINOR) {
        ButtonDefaults.textButtonColors(contentColor = colors.content)
    } else {
        ButtonDefaults.buttonColors(containerColor = colors.container, contentColor = colors.content)
    }
