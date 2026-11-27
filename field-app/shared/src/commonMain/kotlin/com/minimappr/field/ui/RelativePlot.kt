package com.minimappr.field.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.sp
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.ffi.FieldSessionPicture
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

// Drawing style only (no behaviour): sizes in px of the canvas density-free model.
private const val PHONE_DOT_RADIUS_PX = 10f
private const val ENTITY_DOT_RADIUS_PX = 7f
private const val RAY_STROKE_PX = 3f
private const val HYPERBOLA_STROKE_PX = 2f
private const val SCALE_BAR_STROKE_PX = 4f
private const val WEDGE_ALPHA_NEWEST = 0.28f
private const val RAY_ALPHA_NEWEST = 0.95f
/** Each older cone is drawn at this fraction of the next newer one's opacity. */
private const val AGE_ALPHA_DECAY = 0.6f
private const val WEDGE_ARC_STEPS = 24
private const val PLOT_MARGIN_FRACTION = 0.06f
private const val LABEL_TEXT_SP = 12
private const val LABEL_OFFSET_PX = 14f
private const val PLOT_ASPECT_RATIO = 1f

object RelativePlotTestTags {
    const val PLOT = "field-relative-plot"
}

/**
 * The couple's relative picture (no map tiles): both phones at their
 * measured separation, each couple bearing as a mirrored ray pair with its
 * σ wedge, the near-field hyperbola branch and its mirror, entities with a
 * position, and an auto-fit scale bar. A solo phone (or a pair not yet
 * ranged) shows just this phone.
 */
@Composable
fun RelativePlot(picture: FieldSessionPicture?, configuration: FieldLiveViewConfiguration, modifier: Modifier = Modifier) {
    val model = picture?.relativePlotModel(configuration)
    // Positional (index 0 = A, 1 = B): a name can never shift onto the other phone.
    val phoneNames = if (picture != null && model != null) listOf(picture.phoneName(model.nodeA), picture.phoneName(model.nodeB)) else emptyList()
    val textMeasurer = rememberTextMeasurer()
    val colors = MaterialTheme.colorScheme
    val labelStyle = TextStyle(color = colors.onSurface, fontSize = LABEL_TEXT_SP.sp)
    Canvas(modifier.fillMaxWidth().aspectRatio(PLOT_ASPECT_RATIO).testTag(RelativePlotTestTags.PLOT)) {
        drawRect(colors.surfaceVariant)
        if (model == null) {
            drawCircle(colors.primary, PHONE_DOT_RADIUS_PX, center)
            drawLabel(textMeasurer, "this phone", center, labelStyle)
            return@Canvas
        }
        val drawable = size.minDimension * (1 - 2 * PLOT_MARGIN_FRACTION)
        val pixelsPerMeter = (drawable / (2 * model.halfWidthM)).toFloat()
        fun toScreen(point: CouplePlotPoint) = Offset(center.x + point.xM.toFloat() * pixelsPerMeter, center.y - point.yM.toFloat() * pixelsPerMeter)
        clipRect {
            model.cones.forEach { cone -> drawCone(cone, model.halfWidthM * sqrt(2.0), colors.tertiary, ::toScreen) }
        }
        model.entities.forEach { drawCircle(colors.secondary, ENTITY_DOT_RADIUS_PX, toScreen(it)) }
        val phoneA = toScreen(CouplePlotPoint(-model.baselineM / 2, 0.0))
        val phoneB = toScreen(CouplePlotPoint(model.baselineM / 2, 0.0))
        drawLine(colors.outline, phoneA, phoneB, RAY_STROKE_PX)
        listOf(phoneA, phoneB).forEachIndexed { index, position ->
            drawCircle(colors.primary, PHONE_DOT_RADIUS_PX, position)
            phoneNames.getOrNull(index)?.let { name -> drawLabel(textMeasurer, name, position, labelStyle) }
        }
        drawScaleBar(model, pixelsPerMeter, textMeasurer, labelStyle, colors.onSurface)
    }
}

private fun DrawScope.drawCone(cone: PlotCone, rayLengthM: Double, color: Color, toScreen: (CouplePlotPoint) -> Offset) {
    var ageAlpha = 1f
    repeat(cone.ageRank) { ageAlpha *= AGE_ALPHA_DECAY }
    // Both mirror rays alike: a couple cannot tell which side the bird is on.
    listOf(false, true).forEach { mirrored ->
        val sideAlpha = ageAlpha
        val wedge = wedgePolygon(cone.coneAngleRad, cone.coneSigmaRad, rayLengthM, mirrored, WEDGE_ARC_STEPS)
        val wedgePath = Path().apply {
            wedge.forEachIndexed { index, point -> toScreen(point).let { if (index == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) } }
            close()
        }
        drawPath(wedgePath, color.copy(alpha = WEDGE_ALPHA_NEWEST * sideAlpha))
        val ySign = if (mirrored) -1.0 else 1.0
        val rayEnd = CouplePlotPoint(rayLengthM * cos(cone.coneAngleRad), ySign * rayLengthM * sin(cone.coneAngleRad))
        drawLine(color.copy(alpha = RAY_ALPHA_NEWEST * sideAlpha), toScreen(CouplePlotPoint(0.0, 0.0)), toScreen(rayEnd), RAY_STROKE_PX)
        if (cone.hyperbola.size >= 2) {
            val branch = Path().apply {
                cone.hyperbola.forEachIndexed { index, point ->
                    toScreen(CouplePlotPoint(point.xM, ySign * point.yM)).let { if (index == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) }
                }
            }
            drawPath(branch, color.copy(alpha = sideAlpha), style = Stroke(HYPERBOLA_STROKE_PX))
        }
    }
}

private fun DrawScope.drawLabel(textMeasurer: TextMeasurer, text: String, anchor: Offset, style: TextStyle) {
    val layout = textMeasurer.measure(text, style)
    drawText(layout, topLeft = Offset(anchor.x - layout.size.width / 2f, anchor.y + LABEL_OFFSET_PX))
}

private fun DrawScope.drawScaleBar(model: RelativePlotModel, pixelsPerMeter: Float, textMeasurer: TextMeasurer, style: TextStyle, color: Color) {
    val margin = size.minDimension * PLOT_MARGIN_FRACTION
    val start = Offset(margin, size.height - margin)
    val end = Offset(margin + model.scaleBarM.toFloat() * pixelsPerMeter, start.y)
    drawLine(color, start, end, SCALE_BAR_STROKE_PX)
    val label = if (model.scaleBarM >= 1.0) "${model.scaleBarM.toLong()} m" else "${model.scaleBarM} m"
    val layout = textMeasurer.measure(label, style)
    drawText(layout, topLeft = Offset(start.x, start.y - layout.size.height - LABEL_OFFSET_PX / 2))
}
