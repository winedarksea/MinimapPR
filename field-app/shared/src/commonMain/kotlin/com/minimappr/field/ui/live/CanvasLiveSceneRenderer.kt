package com.minimappr.field.ui.live

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minimappr.field.ui.NO_BREAK_SPACE
import com.minimappr.field.ui.theme.FieldSpacing
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

// Drawing style only (no behaviour).
private val SELF_PHONE_DOT_RADIUS = 6.dp
private val PHONE_DOT_RADIUS = 5.dp
private val PHONE_DOT_RING = 2.dp
private val POSITION_DOT_RADIUS = 4.dp
private val ARRAY_EDGE_STROKE = 1.5.dp
private val RANGE_RING_STROKE = 1.dp
private val RANGE_RING_DASH = 4.dp
private val NEWEST_RAY_STROKE = 2.5.dp
private val OLDER_RAY_STROKE = 1.25.dp
private val UNCLEAR_RAY_STROKE = 1.dp
private val UNCLEAR_DASH_ON = 6.dp
private val UNCLEAR_DASH_OFF = 5.dp
private val NEAR_FIELD_STROKE = 1.dp
private val UNCERTAINTY_STROKE = 1.dp
private val HEARD_NEARBY_RADIUS = 16.dp
private val HEARD_NEARBY_RADIUS_STEP = 7.dp
private val HEARD_NEARBY_STROKE = 2.dp
private val SCALE_BAR_STROKE = 2.dp
private val SCALE_BAR_TICK = 4.dp
private val LABEL_DOT_CLEARANCE = 9.dp
private val LABEL_EDGE_MARGIN = 4.dp
private val LABEL_PILL_PADDING = 3.dp
private val LABEL_PILL_CORNER = 4.dp
private val SOUND_LABEL_GAP = 4.dp
private val LABEL_LEADER_FROM = 16.dp
private val LABEL_LEADER_STROKE = 1.dp
private const val LABEL_PILL_ALPHA = 0.85f
private const val WEDGE_ALPHA = 0.22f
private const val RAY_ALPHA = 0.95f
private const val UNCERTAINTY_FILL_ALPHA = 0.18f
private const val HEARD_NEARBY_ALPHA = 0.7f
private const val RANGE_RING_ALPHA = 0.7f
/** Each older shape is drawn at this fraction of the next newer one's opacity. */
private const val AGE_ALPHA_DECAY = 0.55f
/** With a species selected, every other sound's shapes drop to this opacity. */
private const val NOT_HIGHLIGHTED_ALPHA = 0.25f
private const val HIGHLIGHTED_STROKE_FACTOR = 1.6f
private const val WEDGE_ARC_STEPS = 24
/** Sound labels sit this far out along their rays, as a fraction of the view half-extent. */
private const val SOUND_LABEL_RADIUS_FRACTION = 0.72
private const val RANGE_RING_MAXIMUM_COUNT = 6
private const val PHONE_LABEL_TEXT_SP = 12
private const val SOUND_LABEL_TEXT_SP = 11

/**
 * Tile-free Canvas renderer: faint range rings at scale-bar steps, the array
 * (phones, their edges, layout uncertainty), direction rays with ±σ wedges
 * and near-field curves, "heard nearby" rings, phones, a scale bar, and on
 * top the gated positions with names no phone covers. Colours
 * come from the Material scheme, so light and dark follow the theme.
 */
class CanvasLiveSceneRenderer(private val screenConfiguration: LiveScreenConfiguration = LiveScreenConfiguration()) : LiveSceneRenderer {
    @Composable
    override fun Scene(scene: LiveSceneModel, highlightedSoundKey: LiveSoundKey?, modifier: Modifier) {
        val colors = MaterialTheme.colorScheme
        val textMeasurer = rememberTextMeasurer()
        val shape = MaterialTheme.shapes.large
        Canvas(
            modifier
                .clip(shape)
                .background(colors.surfaceContainerLow)
                .border(FieldSpacing.hairlineBorder, colors.outlineVariant, shape)
                .semantics { contentDescription = scene.spokenSummary() }
                .testTag(LiveScreenTestTags.SCENE),
        ) {
            val projection = liveSceneProjection(scene, size.width, size.height, screenConfiguration.sceneCanvasMarginFraction)
            val painter = ScenePainter(this, projection, colors, textMeasurer, highlightedSoundKey, scene)
            clipRect { painter.drawAll() }
        }
    }
}

private fun LiveSceneModel.spokenSummary(): String =
    "Scene relative to phones, not aligned to north: ${phones.size} ${if (phones.size == 1) "phone" else "phones"}, ${positions.size} located, ${directions.size} directions"

/** A sound's name on its pill, whose corner is at [topLeft]. */
private class PillLabel(val layout: TextLayoutResult, val topLeft: Offset, val alpha: Float)

/** One frame's drawing, in back-to-front order. */
private class ScenePainter(
    private val drawScope: DrawScope,
    private val projection: LiveSceneProjection,
    private val colors: ColorScheme,
    private val textMeasurer: TextMeasurer,
    private val highlightedSoundKey: LiveSoundKey?,
    private val scene: LiveSceneModel,
) {
    private val phoneLabelStyle = TextStyle(color = colors.onSurface, fontSize = PHONE_LABEL_TEXT_SP.sp)
    private val soundLabelStyle = TextStyle(color = colors.tertiary, fontSize = SOUND_LABEL_TEXT_SP.sp, fontWeight = FontWeight.SemiBold)
    private val positionLabelStyle = soundLabelStyle.copy(color = colors.secondary)

    fun drawAll() = with(drawScope) {
        drawRangeRings()
        drawArray()
        scene.heardNearby.sortedByDescending { it.ageRank }.forEach { drawHeardNearby(it) }
        scene.directions.sortedByDescending { it.ageRank }.forEach { drawDirection(it) }
        scene.positions.sortedByDescending { it.ageRank }.forEach { drawPositionUncertainty(it) }
        drawPhoneDots()
        drawScaleBar()
        drawLabelsAndBirds()
    }

    private fun offset(point: LiveScenePoint): Offset = projection.toCanvas(point).let { Offset(it.xPx, it.yPx) }

    /** Age fade times the highlight dimming. */
    private fun emphasisAlpha(soundKey: LiveSoundKey, ageRank: Int): Float {
        var alpha = 1f
        repeat(ageRank) { alpha *= AGE_ALPHA_DECAY }
        return if (highlightedSoundKey == null || highlightedSoundKey == soundKey) alpha else alpha * NOT_HIGHLIGHTED_ALPHA
    }

    private fun strokeFactor(soundKey: LiveSoundKey): Float = if (highlightedSoundKey != null && highlightedSoundKey == soundKey) HIGHLIGHTED_STROKE_FACTOR else 1f

    private fun DrawScope.drawRangeRings() {
        val stepPx = projection.metersToPixels(scene.scaleBarMeters)
        if (stepPx <= 0f) return
        val center = offset(scene.viewCenter)
        val farthestCornerPx = hypot(size.width, size.height)
        val dash = PathEffect.dashPathEffect(floatArrayOf(RANGE_RING_DASH.toPx(), RANGE_RING_DASH.toPx()))
        var ring = 1
        while (ring <= RANGE_RING_MAXIMUM_COUNT && ring * stepPx < farthestCornerPx) {
            drawCircle(colors.outlineVariant.copy(alpha = RANGE_RING_ALPHA), ring * stepPx, center, style = Stroke(RANGE_RING_STROKE.toPx(), pathEffect = dash))
            ring++
        }
    }

    private fun DrawScope.drawArray() {
        val phones = scene.phones
        phones.forEachIndexed { index, first ->
            phones.drop(index + 1).forEach { second -> drawLine(colors.outline, offset(first.position), offset(second.position), ARRAY_EDGE_STROKE.toPx()) }
        }
        phones.forEach { phone ->
            val uncertaintyPx = phone.horizontalUncertaintyMeters?.let(projection::metersToPixels) ?: return@forEach
            if (uncertaintyPx <= PHONE_DOT_RADIUS.toPx()) return@forEach
            drawCircle(colors.primary.copy(alpha = UNCERTAINTY_FILL_ALPHA), uncertaintyPx, offset(phone.position))
        }
    }

    private fun DrawScope.drawHeardNearby(ring: LiveSceneHeardNearby) {
        val phone = scene.phones.firstOrNull { it.nodeId == ring.nodeId } ?: return
        val alpha = HEARD_NEARBY_ALPHA * emphasisAlpha(ring.soundKey, ring.ageRank)
        val radius = HEARD_NEARBY_RADIUS.toPx() + ring.ageRank * HEARD_NEARBY_RADIUS_STEP.toPx()
        drawCircle(colors.tertiary.copy(alpha = alpha), radius, offset(phone.position), style = Stroke(HEARD_NEARBY_STROKE.toPx() * strokeFactor(ring.soundKey)))
    }

    private fun DrawScope.drawDirection(direction: LiveSceneDirection) {
        val alpha = emphasisAlpha(direction.soundKey, direction.ageRank)
        val color = colors.tertiary
        // Rays must reach the far corner of a non-square canvas.
        val rayLengthM = projection.pixelsToMeters(hypot(size.width, size.height))
        val rayStroke = when {
            direction.isUnclear -> UNCLEAR_RAY_STROKE
            direction.ageRank == 0 -> NEWEST_RAY_STROKE
            else -> OLDER_RAY_STROKE
        }.toPx() * strokeFactor(direction.soundKey)
        val dashes = if (direction.isUnclear) PathEffect.dashPathEffect(floatArrayOf(UNCLEAR_DASH_ON.toPx(), UNCLEAR_DASH_OFF.toPx())) else null
        val sigma = direction.sigmaRad
        direction.rayAnglesRad.forEach { angle ->
            if (!direction.isUnclear && sigma != null) {
                val wedge = Path().apply {
                    wedgePolygon(direction.apex, angle, sigma, rayLengthM, WEDGE_ARC_STEPS).forEachIndexed { index, point ->
                        offset(point).let { if (index == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) }
                    }
                    close()
                }
                drawPath(wedge, color.copy(alpha = WEDGE_ALPHA * alpha))
            }
            val end = LiveScenePoint(direction.apex.xM + rayLengthM * cos(angle), direction.apex.yM + rayLengthM * sin(angle))
            drawLine(color.copy(alpha = RAY_ALPHA * alpha), offset(direction.apex), offset(end), rayStroke, pathEffect = dashes)
        }
        direction.nearFieldCurves.filter { it.size >= 2 }.forEach { curve ->
            val path = Path().apply { curve.forEachIndexed { index, point -> offset(point).let { if (index == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) } } }
            drawPath(path, color.copy(alpha = alpha), style = Stroke(NEAR_FIELD_STROKE.toPx() * strokeFactor(direction.soundKey)))
        }
    }

    /** The same label beside every ray of the shape, so a mirrored pair never implies a side. */
    private fun DrawScope.directionLabels(direction: LiveSceneDirection): List<PillLabel> {
        val label = direction.label ?: return emptyList()
        val layout = textMeasurer.measure(label, soundLabelStyle)
        val radiusM = scene.viewHalfExtentMeters * SOUND_LABEL_RADIUS_FRACTION
        val gap = SOUND_LABEL_GAP.toPx()
        val pill = pillSize(layout)
        val margin = LABEL_EDGE_MARGIN.toPx()
        return direction.rayAnglesRad.map { angle ->
            val anchor = offset(LiveScenePoint(direction.apex.xM + radiusM * cos(angle), direction.apex.yM + radiusM * sin(angle)))
            val left = if (anchor.x >= center.x) anchor.x + gap else anchor.x - gap - pill.width
            val top = if (anchor.y <= center.y) anchor.y - pill.height - gap else anchor.y + gap
            PillLabel(
                layout,
                Offset(left.coerceIn(margin, (size.width - margin - pill.width).coerceAtLeast(margin)), top.coerceIn(margin, (size.height - margin - pill.height).coerceAtLeast(margin))),
                emphasisAlpha(direction.soundKey, direction.ageRank).coerceAtLeast(NOT_HIGHLIGHTED_ALPHA),
            )
        }
    }

    private fun DrawScope.drawPositionUncertainty(located: LiveScenePosition) {
        val alpha = emphasisAlpha(located.soundKey, located.ageRank)
        val radiusPx = projection.metersToPixels(located.relativeHorizontalSigmaMeters)
        drawCircle(colors.secondary.copy(alpha = UNCERTAINTY_FILL_ALPHA * alpha), radiusPx, offset(located.position))
        drawCircle(colors.secondary.copy(alpha = alpha), radiusPx, offset(located.position), style = Stroke(UNCERTAINTY_STROKE.toPx() * strokeFactor(located.soundKey)))
    }

    private fun DrawScope.drawPhoneDots() = scene.phones.forEach { phone ->
        val center = offset(phone.position)
        val radius = (if (phone.isSelf) SELF_PHONE_DOT_RADIUS else PHONE_DOT_RADIUS).toPx()
        drawCircle(colors.surface, radius + PHONE_DOT_RING.toPx(), center)
        drawCircle(if (phone.isSelf) colors.primary else colors.onSurfaceVariant, radius, center)
    }

    /** Phone names, then directions' names, then the birds with theirs on top of everything. */
    private fun DrawScope.drawLabelsAndBirds() {
        val directionLabels = scene.directions.flatMap { directionLabels(it) }
        // The most recently heard bird chooses its place first and is drawn last.
        val birds = scene.positions.sortedBy { it.ageRank }
        val birdLayouts = birds.map { textMeasurer.measure(it.label, positionLabelStyle) }
        val phoneLayouts = scene.phones.map { textMeasurer.measure(it.displayName, phoneLabelStyle) }
        val labels = placeBirdAndPhoneLabels(
            birds.zip(birdLayouts) { bird, layout -> labelRequest(bird.position, pillSize(layout)) },
            scene.phones.zip(phoneLayouts) { phone, layout -> labelRequest(phone.position, Size(layout.size.width.toFloat(), layout.size.height.toFloat())) },
            directionLabels.map { label -> pillSize(label.layout).let { PixelRect(label.topLeft.x, label.topLeft.y, label.topLeft.x + it.width, label.topLeft.y + it.height) } },
            LiveLabelPlacementBounds(size.width, size.height, LABEL_DOT_CLEARANCE.toPx(), LABEL_EDGE_MARGIN.toPx()),
        )
        phoneLayouts.zip(labels.phones).forEach { (layout, topLeft) -> drawText(layout, topLeft = Offset(topLeft.xPx, topLeft.yPx)) }
        directionLabels.forEach { drawPill(it) }
        birds.indices.reversed().forEach { index ->
            val alpha = emphasisAlpha(birds[index].soundKey, birds[index].ageRank)
            val label = PillLabel(birdLayouts[index], labels.birds[index].let { Offset(it.xPx, it.yPx) }, alpha)
            val dot = offset(birds[index].position)
            drawLeader(dot, label)
            drawCircle(colors.secondary.copy(alpha = alpha), POSITION_DOT_RADIUS.toPx() * strokeFactor(birds[index].soundKey), dot)
            drawPill(label)
        }
    }

    private fun labelRequest(point: LiveScenePoint, size: Size) = offset(point).let { LiveLabelRequest(it.x, it.y, size.width, size.height) }

    private fun DrawScope.pillSize(layout: TextLayoutResult) = Size(layout.size.width + 2 * LABEL_PILL_PADDING.toPx(), layout.size.height + 2 * LABEL_PILL_PADDING.toPx())

    /** Ties a name to its dot when crowding pushed it away. */
    private fun DrawScope.drawLeader(dot: Offset, label: PillLabel) {
        val pill = pillSize(label.layout)
        val nearest = Offset(dot.x.coerceIn(label.topLeft.x, label.topLeft.x + pill.width), dot.y.coerceIn(label.topLeft.y, label.topLeft.y + pill.height))
        if ((nearest - dot).getDistance() <= LABEL_LEADER_FROM.toPx()) return
        drawLine(colors.secondary.copy(alpha = label.alpha), dot, nearest, LABEL_LEADER_STROKE.toPx())
    }

    /** A backing pill keeps the text readable over wedges and lines. */
    private fun DrawScope.drawPill(label: PillLabel) {
        val pad = LABEL_PILL_PADDING.toPx()
        drawRoundRect(colors.surface.copy(alpha = LABEL_PILL_ALPHA * label.alpha), label.topLeft, pillSize(label.layout), CornerRadius(LABEL_PILL_CORNER.toPx()))
        drawText(label.layout, topLeft = label.topLeft + Offset(pad, pad), alpha = label.alpha)
    }

    private fun DrawScope.drawScaleBar() {
        val margin = size.minDimension * MARGIN_FRACTION_FOR_SCALE_BAR
        val start = Offset(margin, size.height - margin)
        val end = Offset(margin + projection.metersToPixels(scene.scaleBarMeters), start.y)
        val tick = SCALE_BAR_TICK.toPx()
        drawLine(colors.onSurface, start, end, SCALE_BAR_STROKE.toPx())
        listOf(start, end).forEach { drawLine(colors.onSurface, Offset(it.x, it.y - tick), Offset(it.x, it.y + tick), SCALE_BAR_STROKE.toPx()) }
        val layout = textMeasurer.measure(scaleBarText(scene.scaleBarMeters), phoneLabelStyle)
        drawText(layout, topLeft = Offset(start.x, start.y - layout.size.height - tick))
    }
}

/** The scale bar sits this far in from the bottom-left corner, as a fraction of the smaller side. */
private const val MARGIN_FRACTION_FOR_SCALE_BAR = 0.05f

internal fun scaleBarText(meters: Double): String = if (meters >= 1.0) "${meters.toLong()}${NO_BREAK_SPACE}m" else "$meters${NO_BREAK_SPACE}m"

/** The ±σ wedge about one ray in scene metres: apex, then the arc at [radiusM]. */
fun wedgePolygon(apex: LiveScenePoint, centerAngleRad: Double, sigmaRad: Double, radiusM: Double, arcSteps: Int): List<LiveScenePoint> {
    val start = centerAngleRad - sigmaRad
    val end = centerAngleRad + sigmaRad
    val arc = (0..arcSteps).map { step ->
        val angle = start + (end - start) * step / arcSteps
        LiveScenePoint(apex.xM + radiusM * cos(angle), apex.yM + radiusM * sin(angle))
    }
    return listOf(apex) + arc
}
