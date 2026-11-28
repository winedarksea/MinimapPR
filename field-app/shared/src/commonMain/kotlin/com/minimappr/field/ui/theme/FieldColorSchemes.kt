package com.minimappr.field.ui.theme

import androidx.compose.material3.ColorScheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.ui.graphics.Color

/**
 * Field palette: forest green primary, moss secondary, sunrise amber
 * tertiary, on warm paper (light) or deep moss-black (dark).
 *
 * Why hand-picked rather than dynamic colour: the app is read in direct
 * sun, so every text/container pair is pinned at WCAG AA or better
 * (FieldColorContrastTest enforces it) instead of trusting a wallpaper
 * derived scheme. Tones follow the Material 3 tonal ladder (40/90/10 light,
 * 80/30/90 dark) of the named hues.
 */
object FieldPaletteTones {
    val forestGreen40 = Color(0xFF2F6A3B)
    val forestGreen80 = Color(0xFF98D59B)
    val forestGreen90 = Color(0xFFB4F1B6)
    val forestGreen10 = Color(0xFF00210A)
    val forestGreen20 = Color(0xFF003915)
    val forestGreen30 = Color(0xFF145225)

    val moss40 = Color(0xFF52634F)
    val moss80 = Color(0xFFB9CCB4)
    val moss90 = Color(0xFFD5E8CF)
    val moss10 = Color(0xFF101F0F)
    val moss20 = Color(0xFF253423)
    val moss30 = Color(0xFF3B4B38)

    val sunriseAmber40 = Color(0xFF7A5900)
    val sunriseAmber80 = Color(0xFFF2BF48)
    val sunriseAmber90 = Color(0xFFFFDEA6)
    val sunriseAmber10 = Color(0xFF261900)
    val sunriseAmber20 = Color(0xFF402D00)
    val sunriseAmber30 = Color(0xFF5C4200)

    val alarmRed40 = Color(0xFFBA1A1A)
    val alarmRed80 = Color(0xFFFFB4AB)
    val alarmRed90 = Color(0xFFFFDAD6)
    val alarmRed10 = Color(0xFF410002)
    val alarmRed20 = Color(0xFF690005)
    val alarmRed30 = Color(0xFF93000A)

    val paper = Color(0xFFF8FAF2)
    val ink = Color(0xFF191D17)
    val nightMoss = Color(0xFF10140F)
    val nightInk = Color(0xFFE0E4DB)
}

/** Light scheme: daylight / direct sun. */
val FieldLightColorScheme: ColorScheme = with(FieldPaletteTones) {
    lightColorScheme(
        primary = forestGreen40,
        onPrimary = Color.White,
        primaryContainer = forestGreen90,
        onPrimaryContainer = forestGreen10,
        inversePrimary = forestGreen80,
        secondary = moss40,
        onSecondary = Color.White,
        secondaryContainer = moss90,
        onSecondaryContainer = moss10,
        tertiary = sunriseAmber40,
        onTertiary = Color.White,
        tertiaryContainer = sunriseAmber90,
        onTertiaryContainer = sunriseAmber10,
        error = alarmRed40,
        onError = Color.White,
        errorContainer = alarmRed90,
        onErrorContainer = alarmRed10,
        background = paper,
        onBackground = ink,
        surface = paper,
        onSurface = ink,
        surfaceVariant = Color(0xFFDEE5D8),
        onSurfaceVariant = Color(0xFF424940),
        surfaceTint = forestGreen40,
        inverseSurface = Color(0xFF2E322B),
        inverseOnSurface = Color(0xFFEFF2E9),
        outline = Color(0xFF72796F),
        outlineVariant = Color(0xFFC2C9BD),
        scrim = Color.Black,
        surfaceBright = paper,
        surfaceDim = Color(0xFFD8DBD3),
        surfaceContainerLowest = Color.White,
        surfaceContainerLow = Color(0xFFF2F5EC),
        surfaceContainer = Color(0xFFECEFE6),
        surfaceContainerHigh = Color(0xFFE7E9E1),
        surfaceContainerHighest = Color(0xFFE1E4DB),
    )
}

/** Dark scheme: dusk / night listening, low glare. */
val FieldDarkColorScheme: ColorScheme = with(FieldPaletteTones) {
    darkColorScheme(
        primary = forestGreen80,
        onPrimary = forestGreen20,
        primaryContainer = forestGreen30,
        onPrimaryContainer = forestGreen90,
        inversePrimary = forestGreen40,
        secondary = moss80,
        onSecondary = moss20,
        secondaryContainer = moss30,
        onSecondaryContainer = moss90,
        tertiary = sunriseAmber80,
        onTertiary = sunriseAmber20,
        tertiaryContainer = sunriseAmber30,
        onTertiaryContainer = sunriseAmber90,
        error = alarmRed80,
        onError = alarmRed20,
        errorContainer = alarmRed30,
        onErrorContainer = alarmRed90,
        background = nightMoss,
        onBackground = nightInk,
        surface = nightMoss,
        onSurface = nightInk,
        surfaceVariant = Color(0xFF424940),
        onSurfaceVariant = Color(0xFFC2C9BD),
        surfaceTint = forestGreen80,
        inverseSurface = nightInk,
        inverseOnSurface = Color(0xFF2E322B),
        outline = Color(0xFF8C9388),
        outlineVariant = Color(0xFF424940),
        scrim = Color.Black,
        surfaceBright = Color(0xFF363A34),
        surfaceDim = nightMoss,
        surfaceContainerLowest = Color(0xFF0B0F0A),
        surfaceContainerLow = Color(0xFF191D17),
        surfaceContainer = Color(0xFF1D211B),
        surfaceContainerHigh = Color(0xFF272B25),
        surfaceContainerHighest = Color(0xFF323630),
    )
}
