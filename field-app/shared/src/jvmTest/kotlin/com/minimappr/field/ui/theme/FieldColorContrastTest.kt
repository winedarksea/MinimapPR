package com.minimappr.field.ui.theme

import androidx.compose.material3.ColorScheme
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.luminance
import com.minimappr.field.ui.components.FieldButtonRole
import com.minimappr.field.ui.components.FieldComponentTestTags
import com.minimappr.field.ui.components.colorsIn
import com.minimappr.field.ui.components.colorsOn
import kotlin.math.max
import kotlin.math.min
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Outdoor readability gate: every text-on-fill pair the components use meets
 * WCAG AA for normal text (4.5:1), and every solid status indicator meets the
 * non-text UI threshold (3:1) against the screen surface and the cards it
 * sits on. A palette tweak that fails this would be unreadable in sun.
 */
class FieldColorContrastTest {
    private val normalTextMinimumContrast = 4.5
    private val nonTextComponentMinimumContrast = 3.0

    private fun contrastRatio(first: Color, second: Color): Double {
        val lighter = max(first.luminance(), second.luminance()).toDouble()
        val darker = min(first.luminance(), second.luminance()).toDouble()
        return (lighter + 0.05) / (darker + 0.05)
    }

    private fun textPairs(scheme: ColorScheme): Map<String, Pair<Color, Color>> = mapOf(
        "primary" to (scheme.primary to scheme.onPrimary),
        "primaryContainer" to (scheme.primaryContainer to scheme.onPrimaryContainer),
        "secondary" to (scheme.secondary to scheme.onSecondary),
        "secondaryContainer" to (scheme.secondaryContainer to scheme.onSecondaryContainer),
        "tertiary" to (scheme.tertiary to scheme.onTertiary),
        "tertiaryContainer" to (scheme.tertiaryContainer to scheme.onTertiaryContainer),
        "error" to (scheme.error to scheme.onError),
        "errorContainer" to (scheme.errorContainer to scheme.onErrorContainer),
        "background" to (scheme.background to scheme.onBackground),
        "surface" to (scheme.surface to scheme.onSurface),
        "surfaceVariant" to (scheme.surfaceVariant to scheme.onSurfaceVariant),
        "inverseSurface" to (scheme.inverseSurface to scheme.inverseOnSurface),
        // FieldCard body + secondary text.
        "cardBody" to (scheme.surfaceContainerLow to scheme.onSurface),
        "cardSecondaryText" to (scheme.surfaceContainerLow to scheme.onSurfaceVariant),
        "sectionTitle" to (scheme.surface to scheme.primary),
    )

    private fun assertSchemeReadable(name: String, scheme: ColorScheme, statusPalette: FieldStatusPalette) {
        textPairs(scheme).forEach { (pairName, colors) ->
            val ratio = contrastRatio(colors.first, colors.second)
            assertTrue(ratio >= normalTextMinimumContrast, "$name $pairName contrast $ratio < $normalTextMinimumContrast")
        }
        // A button without a fill lies on the screen, a card or the top bar.
        FieldButtonRole.entries.forEach { role ->
            val colors = role.colorsIn(scheme)
            val fills = if (colors.container == Color.Transparent) listOf(scheme.surface, scheme.surfaceContainerLow) else listOf(colors.container)
            fills.forEach { fill ->
                val ratio = contrastRatio(fill, colors.content)
                assertTrue(ratio >= normalTextMinimumContrast, "$name $role button contrast $ratio")
            }
        }
        FieldStatusTone.entries.forEach { tone ->
            val toneColors = statusPalette.colorsFor(tone)
            val textRatio = contrastRatio(toneColors.container, toneColors.content)
            assertTrue(textRatio >= normalTextMinimumContrast, "$name $tone chip text contrast $textRatio")
            FieldButtonRole.entries.forEach { role ->
                val button = role.colorsOn(toneColors, scheme)
                val buttonFill = button.container.takeIf { it != Color.Transparent } ?: toneColors.container
                val buttonRatio = contrastRatio(buttonFill, button.content)
                assertTrue(buttonRatio >= normalTextMinimumContrast, "$name $role button text on a $tone message: $buttonRatio")
            }
            val mainFill = FieldButtonRole.MAIN.colorsOn(toneColors, scheme).container
            val standsOut = contrastRatio(mainFill, toneColors.container)
            assertTrue(standsOut >= nonTextComponentMinimumContrast, "$name main button against a $tone message: $standsOut")
            listOf(scheme.surface, scheme.surfaceContainerLow, scheme.surfaceContainerHigh).forEach { background ->
                val indicatorRatio = contrastRatio(toneColors.indicator, background)
                assertTrue(
                    indicatorRatio >= nonTextComponentMinimumContrast,
                    "$name $tone indicator contrast $indicatorRatio against $background",
                )
            }
        }
    }

    @Test
    fun lightSchemeMeetsOutdoorContrast() = assertSchemeReadable("light", FieldLightColorScheme, FieldLightStatusPalette)

    @Test
    fun darkSchemeMeetsOutdoorContrast() = assertSchemeReadable("dark", FieldDarkColorScheme, FieldDarkStatusPalette)

    @Test
    fun everyToneHasADistinctIndicatorColour() {
        listOf(FieldLightStatusPalette, FieldDarkStatusPalette).forEach { palette ->
            val indicators = FieldStatusTone.entries.map { palette.colorsFor(it).indicator }
            assertEquals(indicators.size, indicators.toSet().size)
        }
    }

    @Test
    fun everyButtonRoleLooksDifferent() {
        listOf(FieldLightColorScheme, FieldDarkColorScheme).forEach { scheme ->
            assertEquals(FieldButtonRole.entries.size, FieldButtonRole.entries.map { it.colorsIn(scheme) }.toSet().size)
        }
    }

    @Test
    fun onAColouredMessageTheMainActionKeepsItsColourAndOnlyItIsFilled() {
        listOf(FieldLightColorScheme to FieldLightStatusPalette, FieldDarkColorScheme to FieldDarkStatusPalette).forEach { (scheme, palette) ->
            FieldStatusTone.entries.map(palette::colorsFor).forEach { message ->
                assertEquals(FieldButtonRole.MAIN.colorsIn(scheme), FieldButtonRole.MAIN.colorsOn(message, scheme))
                assertEquals(Color.Transparent, FieldButtonRole.SECONDARY.colorsOn(message, scheme).container)
                assertEquals(FieldButtonRole.entries.size, FieldButtonRole.entries.map { it.colorsOn(message, scheme) }.toSet().size)
            }
        }
    }

    @Test
    fun toneMarkerTagIsStableAndLowercase() {
        assertEquals(
            "field-status-chip-tone-warning",
            FieldComponentTestTags.toneMarkerTag(FieldComponentTestTags.STATUS_CHIP, FieldStatusTone.WARNING),
        )
        assertEquals("live-sync-dot-7-tone-ok", FieldComponentTestTags.toneMarkerTag("live-sync-dot-7", FieldStatusTone.OK))
    }
}
