package com.minimappr.field.ui.live

/** A canvas position in px (y down). */
data class LiveCanvasPoint(val xPx: Float, val yPx: Float)

/**
 * Scene metres → canvas px: the model's square view fitted into the
 * canvas's smaller side minus a margin, centred, y flipped (scene y is up).
 */
data class LiveSceneProjection(
    val viewCenter: LiveScenePoint,
    val pixelsPerMeter: Float,
    val canvasCenterXPx: Float,
    val canvasCenterYPx: Float,
) {
    fun toCanvas(point: LiveScenePoint): LiveCanvasPoint = LiveCanvasPoint(
        canvasCenterXPx + ((point.xM - viewCenter.xM) * pixelsPerMeter).toFloat(),
        canvasCenterYPx - ((point.yM - viewCenter.yM) * pixelsPerMeter).toFloat(),
    )

    fun metersToPixels(meters: Double): Float = (meters * pixelsPerMeter).toFloat()

    fun pixelsToMeters(pixels: Float): Double = pixels.toDouble() / pixelsPerMeter
}

fun liveSceneProjection(scene: LiveSceneModel, canvasWidthPx: Float, canvasHeightPx: Float, marginFraction: Float): LiveSceneProjection {
    val drawableSidePx = minOf(canvasWidthPx, canvasHeightPx) * (1 - 2 * marginFraction)
    return LiveSceneProjection(
        viewCenter = scene.viewCenter,
        pixelsPerMeter = (drawableSidePx / (2 * scene.viewHalfExtentMeters)).toFloat(),
        canvasCenterXPx = canvasWidthPx / 2,
        canvasCenterYPx = canvasHeightPx / 2,
    )
}
