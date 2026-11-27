package com.minimappr.field.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.min
import androidx.compose.ui.unit.sp
import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.classify.FieldSpeciesNameLookup
import com.minimappr.field.ffi.FieldSessionPicture
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

// Drawing style only (no behaviour).
private val PHONE_DOT_RADIUS = 5.dp
private val ENTITY_DOT_RADIUS = 4.dp
private val BASELINE_STROKE = 1.5.dp
private val NEWEST_RAY_STROKE = 2.5.dp
private val OLDER_RAY_STROKE = 1.25.dp
private val LARGE_SIGMA_RAY_STROKE = 1.dp
private val LARGE_SIGMA_DASH_ON = 6.dp
private val LARGE_SIGMA_DASH_OFF = 5.dp
private val HYPERBOLA_STROKE = 1.dp
private val SCALE_BAR_STROKE = 2.dp
private val LABEL_DOT_CLEARANCE = 9.dp
private val LABEL_EDGE_MARGIN = 4.dp
private val SPECIES_LABEL_GAP = 4.dp
private val SPECIES_LABEL_PILL_PADDING = 3.dp
private val SPECIES_LABEL_PILL_CORNER = 4.dp
/** The label's backing pill: opaque enough to read over wedges, still showing the ray through it. */
private const val SPECIES_LABEL_PILL_ALPHA = 0.85f
private const val WEDGE_ALPHA_NEWEST = 0.22f
private const val RAY_ALPHA_NEWEST = 0.95f
/** Each older cone is drawn at this fraction of the next newer one's opacity. */
private const val AGE_ALPHA_DECAY = 0.55f
private const val WEDGE_ARC_STEPS = 24
private const val PLOT_MARGIN_FRACTION = 0.06f
/** The newest bearing's species label sits this far out along its rays, as a fraction of the plot half-width. */
private const val SPECIES_LABEL_RADIUS_FRACTION = 0.72
private const val LABEL_TEXT_SP = 12
private const val SPECIES_LABEL_TEXT_SP = 11

object RelativePlotTestTags {
    const val PLOT = "field-relative-plot"
}

/**
 * The couple's relative picture (no map tiles): both phones at their
 * measured separation, the newest few couple bearings (one per call) as
 * mirrored ray pairs fading by age, σ wedges only where σ is usefully
 * small, the near-field hyperbola branch and its mirror, entities with a
 * position, and an auto-fit scale bar. A solo phone (or a pair not yet
 * ranged) shows just this phone. Square, but capped at a fraction of the
 * window height so the species list stays above the fold.
 */
@Composable
fun RelativePlot(
    picture: FieldSessionPicture?,
    names: FieldSpeciesNameLookup,
    configuration: FieldLiveViewConfiguration,
    modifier: Modifier = Modifier,
) {
    val model = picture?.relativePlotModel(configuration, names)
    // Positional (index 0 = A, 1 = B): a name can never shift onto the other phone.
    val phoneNames = if (picture != null && model != null) listOf(picture.phoneName(model.nodeA), picture.phoneName(model.nodeB)) else emptyList()
    val screenXSign = if (model?.mirrorHorizontally == true) -1f else 1f
    val textMeasurer = rememberTextMeasurer()
    val colors = MaterialTheme.colorScheme
    val labelStyle = TextStyle(color = colors.onSurface, fontSize = LABEL_TEXT_SP.sp)
    val speciesLabelStyle = TextStyle(color = colors.tertiary, fontSize = SPECIES_LABEL_TEXT_SP.sp, fontWeight = FontWeight.SemiBold)
    val windowHeight = with(LocalDensity.current) { LocalWindowInfo.current.containerSize.height.toDp() }
    BoxWithConstraints(modifier.fillMaxWidth()) {
        val plotHeight = min(maxWidth, windowHeight * configuration.plotMaximumHeightFractionOfWindow)
        Canvas(Modifier.fillMaxWidth().height(plotHeight).testTag(RelativePlotTestTags.PLOT)) {
            drawRect(colors.surfaceVariant)
            if (model == null) {
                drawCircle(colors.primary, PHONE_DOT_RADIUS.toPx(), center)
                drawPhoneLabels(textMeasurer, listOf("this phone"), center, center, labelStyle)
                return@Canvas
            }
            val drawable = size.minDimension * (1 - 2 * PLOT_MARGIN_FRACTION)
            val pixelsPerMeter = (drawable / (2 * model.halfWidthM)).toFloat()
            fun toScreen(point: CouplePlotPoint) = Offset(center.x + screenXSign * point.xM.toFloat() * pixelsPerMeter, center.y - point.yM.toFloat() * pixelsPerMeter)
            // Rays must reach the far corner of a non-square canvas.
            val rayLengthM = sqrt((size.width * size.width + size.height * size.height).toDouble()) / 2 / pixelsPerMeter
            val newestCone = model.cones.firstOrNull { it.ageRank == 0 }
            clipRect {
                // Oldest first so the newest draws on top.
                model.cones.sortedByDescending { it.ageRank }.forEach { cone -> drawCone(cone, rayLengthM, colors.tertiary, ::toScreen) }
                newestCone?.newestSpeciesLabel?.let { label ->
                    drawSpeciesLabelOnBothRays(textMeasurer, label, newestCone, model.halfWidthM, speciesLabelStyle, colors.surface, ::toScreen)
                }
            }
            model.entities.forEach { drawCircle(colors.secondary, ENTITY_DOT_RADIUS.toPx(), toScreen(it)) }
            val phoneA = toScreen(CouplePlotPoint(-model.baselineM / 2, 0.0))
            val phoneB = toScreen(CouplePlotPoint(model.baselineM / 2, 0.0))
            drawLine(colors.outline, phoneA, phoneB, BASELINE_STROKE.toPx())
            listOf(phoneA, phoneB).forEach { drawCircle(colors.primary, PHONE_DOT_RADIUS.toPx(), it) }
            // Label placement expects screen order (left dot first).
            if (phoneA.x <= phoneB.x) {
                drawPhoneLabels(textMeasurer, phoneNames, phoneA, phoneB, labelStyle)
            } else {
                drawPhoneLabels(textMeasurer, phoneNames.reversed(), phoneB, phoneA, labelStyle)
            }
            drawScaleBar(model, pixelsPerMeter, textMeasurer, labelStyle, colors.onSurface)
        }
    }
}

private fun DrawScope.drawCone(cone: PlotCone, rayLengthM: Double, color: Color, toScreen: (CouplePlotPoint) -> Offset) {
    var ageAlpha = 1f
    repeat(cone.ageRank) { ageAlpha *= AGE_ALPHA_DECAY }
    val rayStroke = when {
        cone.hasLargeSigma -> LARGE_SIGMA_RAY_STROKE
        cone.ageRank == 0 -> NEWEST_RAY_STROKE
        else -> OLDER_RAY_STROKE
    }.toPx()
    val dashes = if (cone.hasLargeSigma) PathEffect.dashPathEffect(floatArrayOf(LARGE_SIGMA_DASH_ON.toPx(), LARGE_SIGMA_DASH_OFF.toPx())) else null
    // Both mirror rays alike: a couple cannot tell which side the bird is on.
    listOf(false, true).forEach { mirrored ->
        if (!cone.hasLargeSigma) {
            val wedge = wedgePolygon(cone.coneAngleRad, cone.coneSigmaRad, rayLengthM, mirrored, WEDGE_ARC_STEPS)
            val wedgePath = Path().apply {
                wedge.forEachIndexed { index, point -> toScreen(point).let { if (index == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) } }
                close()
            }
            drawPath(wedgePath, color.copy(alpha = WEDGE_ALPHA_NEWEST * ageAlpha))
        }
        val ySign = if (mirrored) -1.0 else 1.0
        val rayEnd = CouplePlotPoint(rayLengthM * cos(cone.coneAngleRad), ySign * rayLengthM * sin(cone.coneAngleRad))
        drawLine(color.copy(alpha = RAY_ALPHA_NEWEST * ageAlpha), toScreen(CouplePlotPoint(0.0, 0.0)), toScreen(rayEnd), rayStroke, pathEffect = dashes)
        if (!cone.hasLargeSigma && cone.hyperbola.size >= 2) {
            val branch = Path().apply {
                cone.hyperbola.forEachIndexed { index, point ->
                    toScreen(CouplePlotPoint(point.xM, ySign * point.yM)).let { if (index == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) }
                }
            }
            drawPath(branch, color.copy(alpha = ageAlpha), style = Stroke(HYPERBOLA_STROKE.toPx()))
        }
    }
}

/** The same label beside both mirror rays, so it never implies a side. */
private fun DrawScope.drawSpeciesLabelOnBothRays(
    textMeasurer: TextMeasurer,
    label: String,
    cone: PlotCone,
    halfWidthM: Double,
    style: TextStyle,
    pillColor: Color,
    toScreen: (CouplePlotPoint) -> Offset,
) {
    val layout = textMeasurer.measure(label, style)
    val pad = SPECIES_LABEL_PILL_PADDING.toPx()
    val radiusM = halfWidthM * SPECIES_LABEL_RADIUS_FRACTION
    val gap = SPECIES_LABEL_GAP.toPx()
    listOf(1.0, -1.0).forEach { ySign ->
        val anchor = toScreen(CouplePlotPoint(radiusM * cos(cone.coneAngleRad), ySign * radiusM * sin(cone.coneAngleRad)))
        // Beside the ray, away from the plot's vertical centre line (in screen terms, so a mirrored plot works), kept inside the canvas.
        val left = if (anchor.x >= center.x) anchor.x + gap else anchor.x - gap - layout.size.width
        val top = if (ySign > 0) anchor.y - layout.size.height - gap else anchor.y + gap
        val topLeft = Offset(
            left.coerceIn(gap + pad, (size.width - gap - pad - layout.size.width).coerceAtLeast(gap + pad)),
            top.coerceIn(gap + pad, (size.height - gap - pad - layout.size.height).coerceAtLeast(gap + pad)),
        )
        drawRoundRect(
            pillColor.copy(alpha = SPECIES_LABEL_PILL_ALPHA),
            topLeft = Offset(topLeft.x - pad, topLeft.y - pad),
            size = Size(layout.size.width + 2 * pad, layout.size.height + 2 * pad),
            cornerRadius = CornerRadius(SPECIES_LABEL_PILL_CORNER.toPx()),
        )
        drawText(layout, topLeft = topLeft)
    }
}

private fun DrawScope.drawPhoneLabels(textMeasurer: TextMeasurer, names: List<String>, phoneA: Offset, phoneB: Offset, style: TextStyle) {
    val layouts = names.map { textMeasurer.measure(it, style) }
    val layoutA = layouts.getOrNull(0) ?: return
    val layoutB = layouts.getOrNull(1)
    if (layoutB == null) {
        // Solo: one label under the single dot.
        drawText(layoutA, topLeft = Offset(phoneA.x - layoutA.size.width / 2f, phoneA.y + LABEL_DOT_CLEARANCE.toPx()))
        return
    }
    val positions = placePhoneLabels(
        PhoneLabelLayoutInput(
            phoneAXPx = phoneA.x,
            phoneBXPx = phoneB.x,
            baselineYPx = phoneA.y,
            labelAWidthPx = layoutA.size.width.toFloat(),
            labelBWidthPx = layoutB.size.width.toFloat(),
            labelHeightPx = maxOf(layoutA.size.height, layoutB.size.height).toFloat(),
            canvasWidthPx = size.width,
            canvasHeightPx = size.height,
            dotClearancePx = LABEL_DOT_CLEARANCE.toPx(),
            edgeMarginPx = LABEL_EDGE_MARGIN.toPx(),
        )
    )
    drawText(layoutA, topLeft = Offset(positions.labelA.xPx, positions.labelA.yPx))
    drawText(layoutB, topLeft = Offset(positions.labelB.xPx, positions.labelB.yPx))
}

private fun DrawScope.drawScaleBar(model: RelativePlotModel, pixelsPerMeter: Float, textMeasurer: TextMeasurer, style: TextStyle, color: Color) {
    val margin = size.minDimension * PLOT_MARGIN_FRACTION
    val start = Offset(margin, size.height - margin)
    val end = Offset(margin + model.scaleBarM.toFloat() * pixelsPerMeter, start.y)
    drawLine(color, start, end, SCALE_BAR_STROKE.toPx())
    val label = if (model.scaleBarM >= 1.0) "${model.scaleBarM.toLong()} m" else "${model.scaleBarM} m"
    val layout = textMeasurer.measure(label, style)
    drawText(layout, topLeft = Offset(start.x, start.y - layout.size.height - LABEL_DOT_CLEARANCE.toPx() / 2))
}
