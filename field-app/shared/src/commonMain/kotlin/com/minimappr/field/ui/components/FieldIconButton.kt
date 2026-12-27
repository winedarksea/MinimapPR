package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.size
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.PathBuilder
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.minimappr.field.ui.theme.FieldSpacing
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** The app's icons, drawn here because it has no icon library. */
object FieldIcons {
    val size = 24.dp

    /** Mirrored in right-to-left languages. */
    val BackArrow: ImageVector by lazy {
        icon("FieldBackArrow", autoMirror = true) {
            polygon(listOf(Offset(20f, 11f), Offset(7.8f, 11f), Offset(13.4f, 5.4f), Offset(12f, 4f), Offset(4f, 12f), Offset(12f, 20f), Offset(13.4f, 18.6f), Offset(7.8f, 13f), Offset(20f, 13f)))
        }
    }

    val SettingsGear: ImageVector by lazy {
        icon("FieldSettingsGear") {
            polygon(gearOutline())
            // Even-odd filling leaves the hub open.
            polygon(List(HUB_CORNERS) { onCircle(HUB_RADIUS, it * FULL_TURN / HUB_CORNERS) })
        }
    }

    private const val VIEWPORT = 24f
    private const val FULL_TURN = 2 * PI
    private const val GEAR_TEETH = 8
    private const val TOOTH_TIP_RADIUS = 10.0
    private const val TOOTH_ROOT_RADIUS = 7.2
    private const val HUB_RADIUS = 3.2
    private const val HUB_CORNERS = 32

    /** Half a tooth's width at its root and its tip, as parts of the turn from one tooth to the next. */
    private const val HALF_TOOTH_AT_ROOT = 0.30
    private const val HALF_TOOTH_AT_TIP = 0.19

    private fun icon(name: String, autoMirror: Boolean = false, draw: PathBuilder.() -> Unit): ImageVector =
        ImageVector.Builder(name, size, size, VIEWPORT, VIEWPORT, autoMirror = autoMirror)
            .path(fill = SolidColor(Color.Black), pathFillType = PathFillType.EvenOdd, pathBuilder = draw)
            .build()

    private fun gearOutline(): List<Offset> = (0 until GEAR_TEETH).flatMap { tooth ->
        val toothTurn = FULL_TURN / GEAR_TEETH
        listOf(-HALF_TOOTH_AT_ROOT to TOOTH_ROOT_RADIUS, -HALF_TOOTH_AT_TIP to TOOTH_TIP_RADIUS, HALF_TOOTH_AT_TIP to TOOTH_TIP_RADIUS, HALF_TOOTH_AT_ROOT to TOOTH_ROOT_RADIUS)
            .map { (fromToothMiddle, radius) -> onCircle(radius, (tooth + fromToothMiddle) * toothTurn) }
    }

    private fun onCircle(radius: Double, angle: Double) =
        Offset((VIEWPORT / 2 + radius * sin(angle)).toFloat(), (VIEWPORT / 2 - radius * cos(angle)).toFloat())

    private fun PathBuilder.polygon(corners: List<Offset>) {
        moveTo(corners.first().x, corners.first().y)
        corners.drop(1).forEach { lineTo(it.x, it.y) }
        close()
    }
}

/** An icon that is a button; [spokenLabel] is the only word for it, so it says what a tap does. */
@Composable
fun FieldIconButton(icon: ImageVector, spokenLabel: String, onClick: () -> Unit, modifier: Modifier = Modifier, testTag: String = "") {
    IconButton(onClick = onClick, modifier = modifier.size(FieldSpacing.minimumTouchTarget).testTag(testTag)) {
        Icon(icon, contentDescription = spokenLabel)
    }
}

/** How far an icon lies inside its touch target: moved out by this, the icon and not the empty rim lines up with the content. */
internal val fieldIconButtonInset = (FieldSpacing.minimumTouchTarget - FieldIcons.size) / 2
