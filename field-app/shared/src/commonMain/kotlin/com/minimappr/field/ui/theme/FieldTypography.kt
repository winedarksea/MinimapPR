package com.minimappr.field.ui.theme

import androidx.compose.material3.Typography
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.sp

/**
 * Type scale: the system sans (no bundled font, keeps the APK small) on the
 * Material 3 scale, with body and label sizes one step up and titles
 * semi-bold, because the screen is glanced at outdoors at arm's length.
 * Sizes are in sp, so the user's font-scale setting still applies.
 */
object FieldTypeScale {
    val displaySmallSize = 34.sp
    val headlineLargeSize = 30.sp
    val headlineMediumSize = 26.sp
    val headlineSmallSize = 23.sp
    val titleLargeSize = 21.sp
    val titleMediumSize = 17.sp
    val titleSmallSize = 15.sp
    val bodyLargeSize = 17.sp
    val bodyMediumSize = 15.sp
    val bodySmallSize = 13.sp
    val labelLargeSize = 15.sp
    val labelMediumSize = 13.sp
    val labelSmallSize = 12.sp

    /** Line height = size x this (Material's ~1.3-1.5 band). */
    const val BODY_LINE_HEIGHT_MULTIPLIER = 1.45f
    const val TITLE_LINE_HEIGHT_MULTIPLIER = 1.3f
}

private fun fieldTextStyle(size: TextUnit, weight: FontWeight, lineHeightMultiplier: Float) =
    TextStyle(fontSize = size, fontWeight = weight, lineHeight = size * lineHeightMultiplier)

val FieldTypography: Typography = with(FieldTypeScale) {
    Typography(
        displaySmall = fieldTextStyle(displaySmallSize, FontWeight.Normal, TITLE_LINE_HEIGHT_MULTIPLIER),
        headlineLarge = fieldTextStyle(headlineLargeSize, FontWeight.SemiBold, TITLE_LINE_HEIGHT_MULTIPLIER),
        headlineMedium = fieldTextStyle(headlineMediumSize, FontWeight.SemiBold, TITLE_LINE_HEIGHT_MULTIPLIER),
        headlineSmall = fieldTextStyle(headlineSmallSize, FontWeight.SemiBold, TITLE_LINE_HEIGHT_MULTIPLIER),
        titleLarge = fieldTextStyle(titleLargeSize, FontWeight.SemiBold, TITLE_LINE_HEIGHT_MULTIPLIER),
        titleMedium = fieldTextStyle(titleMediumSize, FontWeight.SemiBold, TITLE_LINE_HEIGHT_MULTIPLIER),
        titleSmall = fieldTextStyle(titleSmallSize, FontWeight.Medium, TITLE_LINE_HEIGHT_MULTIPLIER),
        bodyLarge = fieldTextStyle(bodyLargeSize, FontWeight.Normal, BODY_LINE_HEIGHT_MULTIPLIER),
        bodyMedium = fieldTextStyle(bodyMediumSize, FontWeight.Normal, BODY_LINE_HEIGHT_MULTIPLIER),
        bodySmall = fieldTextStyle(bodySmallSize, FontWeight.Normal, BODY_LINE_HEIGHT_MULTIPLIER),
        labelLarge = fieldTextStyle(labelLargeSize, FontWeight.Medium, TITLE_LINE_HEIGHT_MULTIPLIER),
        labelMedium = fieldTextStyle(labelMediumSize, FontWeight.Medium, TITLE_LINE_HEIGHT_MULTIPLIER),
        labelSmall = fieldTextStyle(labelSmallSize, FontWeight.Medium, TITLE_LINE_HEIGHT_MULTIPLIER),
    )
}
