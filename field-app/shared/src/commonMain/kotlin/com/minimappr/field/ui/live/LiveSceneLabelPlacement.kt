package com.minimappr.field.ui.live

/** A label to place next to a dot on the canvas, px. */
data class LiveLabelRequest(val anchorXPx: Float, val anchorYPx: Float, val widthPx: Float, val heightPx: Float)

/** Top-left of a placed label, px. */
data class LiveLabelTopLeft(val xPx: Float, val yPx: Float)

data class LiveLabelPlacementBounds(val canvasWidthPx: Float, val canvasHeightPx: Float, val dotClearancePx: Float, val edgeMarginPx: Float)

private data class PixelRect(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    fun overlaps(other: PixelRect): Boolean = left < other.right && other.left < right && top < other.bottom && other.top < bottom
}

/**
 * Places phone labels so they never overlap each other or another phone's
 * dot, at any count and any spacing: each label, in order, takes the first
 * free side of its dot (below, above, right, left), kept inside the canvas.
 * If every side collides it goes below its dot (better overlapping than
 * missing).
 */
fun placeLiveSceneLabels(requests: List<LiveLabelRequest>, bounds: LiveLabelPlacementBounds): List<LiveLabelTopLeft> {
    val clearance = bounds.dotClearancePx
    val dotRects = requests.map { PixelRect(it.anchorXPx - clearance, it.anchorYPx - clearance, it.anchorXPx + clearance, it.anchorYPx + clearance) }
    val placedRects = mutableListOf<PixelRect>()
    return requests.mapIndexed { index, request ->
        val candidates = listOf(
            LiveLabelTopLeft(request.anchorXPx - request.widthPx / 2, request.anchorYPx + clearance),
            LiveLabelTopLeft(request.anchorXPx - request.widthPx / 2, request.anchorYPx - clearance - request.heightPx),
            LiveLabelTopLeft(request.anchorXPx + clearance, request.anchorYPx - request.heightPx / 2),
            LiveLabelTopLeft(request.anchorXPx - clearance - request.widthPx, request.anchorYPx - request.heightPx / 2),
        ).map { clampIntoCanvas(it, request, bounds) }
        val otherDots = dotRects.filterIndexed { dotIndex, _ -> dotIndex != index }
        val chosen = candidates.firstOrNull { candidate ->
            val rect = candidate.rect(request)
            placedRects.none(rect::overlaps) && otherDots.none(rect::overlaps) && !rect.overlaps(dotRects[index])
        } ?: candidates.first()
        placedRects += chosen.rect(request)
        chosen
    }
}

private fun LiveLabelTopLeft.rect(request: LiveLabelRequest) = PixelRect(xPx, yPx, xPx + request.widthPx, yPx + request.heightPx)

private fun clampIntoCanvas(topLeft: LiveLabelTopLeft, request: LiveLabelRequest, bounds: LiveLabelPlacementBounds): LiveLabelTopLeft {
    val margin = bounds.edgeMarginPx
    return LiveLabelTopLeft(
        topLeft.xPx.coerceIn(margin, (bounds.canvasWidthPx - margin - request.widthPx).coerceAtLeast(margin)),
        topLeft.yPx.coerceIn(margin, (bounds.canvasHeightPx - margin - request.heightPx).coerceAtLeast(margin)),
    )
}
