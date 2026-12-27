package com.minimappr.field.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Shapes
import androidx.compose.runtime.Composable
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** Corner radii. Cards use medium/large; chips use small. */
object FieldCornerRadius {
    val extraSmall = 4.dp
    val small = 8.dp
    val medium = 12.dp
    val large = 16.dp
    val extraLarge = 24.dp
}

val FieldShapes = Shapes(
    extraSmall = RoundedCornerShape(FieldCornerRadius.extraSmall),
    small = RoundedCornerShape(FieldCornerRadius.small),
    medium = RoundedCornerShape(FieldCornerRadius.medium),
    large = RoundedCornerShape(FieldCornerRadius.large),
    extraLarge = RoundedCornerShape(FieldCornerRadius.extraLarge),
)

/**
 * Spacing and size tokens. Screens use these instead of literal dp so the
 * whole app tightens or loosens together (e.g. for the 720p A03s).
 */
object FieldSpacing {
    val extraSmall = 4.dp
    val small = 8.dp
    val medium = 12.dp
    val large = 16.dp
    val extraLarge = 24.dp
    val extraExtraLarge = 32.dp

    /** Left/right margin of every screen, inside the system-bar insets. */
    val screenGutter = 16.dp
    /** Vertical gap between stacked cards / sections on a screen. */
    val sectionGap = 16.dp
    /** Between a heading or label and the text that explains it. Grows with the text, or it would look closed at large sizes. */
    val headingToDescription: Dp
        @Composable get() = with(LocalDensity.current) { 6.sp.toDp() }
    /** Padding inside a card. */
    val cardContentPadding = 16.dp
    /** Accessibility floor for anything tappable (Material / Android guidance). */
    val minimumTouchTarget = 48.dp
    /** Title bar with the back arrow. */
    val topBarMinimumHeight = 56.dp
    /** The one main action of a screen (Start's Listen), found without looking for it. */
    val primaryActionMinimumHeight = 120.dp
    /** Diameter of the per-phone sync dot. */
    val syncDotDiameter = 10.dp
    /** Diameter of the leading dot inside a status chip. */
    val statusChipIndicatorDiameter = 8.dp
    /** Status chip height; below the touch target because chips are not tappable by default. */
    val statusChipHeight = 28.dp
    /** Hairline border on outlined cards and dots (dots need it on a same-hue background). */
    val hairlineBorder = 1.dp
    /** Highlighted card border (e.g. species row selected in the scene). */
    val emphasisBorder = 2.dp
}
