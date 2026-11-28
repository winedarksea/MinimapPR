package com.minimappr.field.ui.theme

import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.Color

/**
 * Semantic status tone shared by chips, banners and sync dots. Screens map
 * their own states onto these four; components never pick colours from raw
 * state, so "warning" looks the same on Start, Settings and Live.
 */
enum class FieldStatusTone {
    /** Ready / synced / working as intended. */
    OK,
    /** Degraded but usable (phone warm, weak sync, model downloading). */
    WARNING,
    /** Blocks use until fixed (model missing, permission denied, desynced). */
    PROBLEM,
    /** Informational, no judgement (waiting, unknown yet). */
    NEUTRAL,
}

/**
 * Colours for one tone. [container]/[content] are the chip or banner fill and
 * its text (AA contrast); [indicator] is a solid mark (sync dot, chip leading
 * dot) that must stand out against the plain surface.
 */
@Immutable
data class FieldStatusToneColors(
    val container: Color,
    val content: Color,
    val indicator: Color,
)

/** The four tones for one colour scheme (light or dark). */
@Immutable
data class FieldStatusPalette(
    val ok: FieldStatusToneColors,
    val warning: FieldStatusToneColors,
    val problem: FieldStatusToneColors,
    val neutral: FieldStatusToneColors,
) {
    fun colorsFor(tone: FieldStatusTone): FieldStatusToneColors = when (tone) {
        FieldStatusTone.OK -> ok
        FieldStatusTone.WARNING -> warning
        FieldStatusTone.PROBLEM -> problem
        FieldStatusTone.NEUTRAL -> neutral
    }
}

val FieldLightStatusPalette = FieldStatusPalette(
    ok = FieldStatusToneColors(container = Color(0xFFC8EFC4), content = Color(0xFF0A2E0F), indicator = Color(0xFF2E7D32)),
    warning = FieldStatusToneColors(container = Color(0xFFFFE08A), content = Color(0xFF2B1F00), indicator = Color(0xFFA06E00)),
    problem = FieldStatusToneColors(
        container = FieldPaletteTones.alarmRed90,
        content = FieldPaletteTones.alarmRed10,
        indicator = FieldPaletteTones.alarmRed40,
    ),
    neutral = FieldStatusToneColors(container = Color(0xFFE1E4DB), content = Color(0xFF424940), indicator = Color(0xFF72796F)),
)

val FieldDarkStatusPalette = FieldStatusPalette(
    ok = FieldStatusToneColors(container = Color(0xFF1F4D24), content = Color(0xFFC8EFC4), indicator = Color(0xFF7BD68A)),
    warning = FieldStatusToneColors(container = Color(0xFF5A4300), content = Color(0xFFFFE08A), indicator = FieldPaletteTones.sunriseAmber80),
    problem = FieldStatusToneColors(
        container = FieldPaletteTones.alarmRed30,
        content = FieldPaletteTones.alarmRed90,
        indicator = FieldPaletteTones.alarmRed80,
    ),
    neutral = FieldStatusToneColors(container = Color(0xFF323630), content = Color(0xFFC2C9BD), indicator = Color(0xFF8C9388)),
)
