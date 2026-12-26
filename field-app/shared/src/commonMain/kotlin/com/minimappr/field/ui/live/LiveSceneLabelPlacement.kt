package com.minimappr.field.ui.live

/** A label to place next to a dot on the canvas, px. */
data class LiveLabelRequest(val anchorXPx: Float, val anchorYPx: Float, val widthPx: Float, val heightPx: Float)

/** Top-left of a placed label, px. */
data class LiveLabelTopLeft(val xPx: Float, val yPx: Float)

data class LiveLabelPlacementBounds(
    val canvasWidthPx: Float,
    val canvasHeightPx: Float,
    val dotClearancePx: Float,
    val edgeMarginPx: Float,
    /** How often a label may move half its height further from its dot to find room. */
    val maximumDistanceStepCount: Int = 14,
)

/** A rectangle on the canvas, px. */
internal data class PixelRect(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    fun overlaps(other: PixelRect): Boolean = left < other.right && other.left < right && top < other.bottom && other.top < bottom

    fun overlapAreaPx(other: PixelRect): Float =
        if (overlaps(other)) (minOf(right, other.right) - maxOf(left, other.left)) * (minOf(bottom, other.bottom) - maxOf(top, other.top)) else 0f
}

/** The labels of one scene: [birds] and [phones] in the order they were asked for. */
internal data class LiveSceneLabels(val birds: List<LiveLabelTopLeft>, val phones: List<LiveLabelTopLeft>)

/**
 * Bird names choose first, clear of every phone's dot; phone names take what
 * is left. People look at the scene for the bird, and know their phones.
 * [directionLabels] are already placed and in the way of both.
 */
internal fun placeBirdAndPhoneLabels(
    birds: List<LiveLabelRequest>,
    phones: List<LiveLabelRequest>,
    directionLabels: List<PixelRect>,
    bounds: LiveLabelPlacementBounds,
): LiveSceneLabels {
    val birdLabels = placeLiveSceneLabels(birds, bounds, obstacles = phones.map { it.dotRect(bounds) } + directionLabels)
    val birdRects = birds.zip(birdLabels) { request, topLeft -> topLeft.rect(request) }
    val phoneLabels = placeLiveSceneLabels(phones, bounds, obstacles = birdRects + birds.map { it.dotRect(bounds) } + directionLabels)
    return LiveSceneLabels(birdLabels, phoneLabels)
}

/**
 * Places labels so they never overlap each other, an [obstacles] rectangle
 * or any dot, at any count and any spacing: each label, in order, takes the
 * nearest free place around its dot (below, above, right, left, then the
 * corners), kept inside the canvas. If none is free it takes the one that
 * covers least (better overlapping than missing).
 */
internal fun placeLiveSceneLabels(requests: List<LiveLabelRequest>, bounds: LiveLabelPlacementBounds, obstacles: List<PixelRect> = emptyList()): List<LiveLabelTopLeft> {
    val taken = (requests.map { it.dotRect(bounds) } + obstacles).toMutableList()
    return requests.map { request ->
        val candidates = (0..bounds.maximumDistanceStepCount).asSequence()
            .flatMap { step -> candidatesAt(bounds.dotClearancePx + step * request.heightPx / 2, request) }
            .map { clampIntoCanvas(it, request, bounds) }
        val chosen = candidates.firstOrNull { candidate -> taken.none(candidate.rect(request)::overlaps) }
            ?: candidates.minBy { candidate -> taken.sumOf { candidate.rect(request).overlapAreaPx(it).toDouble() } }
        taken += chosen.rect(request)
        chosen
    }
}

private fun candidatesAt(distancePx: Float, request: LiveLabelRequest): List<LiveLabelTopLeft> {
    val centredX = request.anchorXPx - request.widthPx / 2
    val centredY = request.anchorYPx - request.heightPx / 2
    val below = request.anchorYPx + distancePx
    val above = request.anchorYPx - distancePx - request.heightPx
    val right = request.anchorXPx + distancePx
    val left = request.anchorXPx - distancePx - request.widthPx
    return listOf(
        LiveLabelTopLeft(centredX, below), LiveLabelTopLeft(centredX, above), LiveLabelTopLeft(right, centredY), LiveLabelTopLeft(left, centredY),
        LiveLabelTopLeft(right, below), LiveLabelTopLeft(left, below), LiveLabelTopLeft(right, above), LiveLabelTopLeft(left, above),
    )
}

private fun LiveLabelRequest.dotRect(bounds: LiveLabelPlacementBounds): PixelRect = bounds.dotClearancePx.let { PixelRect(anchorXPx - it, anchorYPx - it, anchorXPx + it, anchorYPx + it) }

internal fun LiveLabelTopLeft.rect(request: LiveLabelRequest) = PixelRect(xPx, yPx, xPx + request.widthPx, yPx + request.heightPx)

private fun clampIntoCanvas(topLeft: LiveLabelTopLeft, request: LiveLabelRequest, bounds: LiveLabelPlacementBounds): LiveLabelTopLeft {
    val margin = bounds.edgeMarginPx
    return LiveLabelTopLeft(
        topLeft.xPx.coerceIn(margin, (bounds.canvasWidthPx - margin - request.widthPx).coerceAtLeast(margin)),
        topLeft.yPx.coerceIn(margin, (bounds.canvasHeightPx - margin - request.heightPx).coerceAtLeast(margin)),
    )
}
