package com.minimappr.field.ui

/** Top-left corner of a text label on the plot canvas, in px. */
data class LabelTopLeft(val xPx: Float, val yPx: Float)

/** Measured label sizes and where the two phone dots sit on the canvas (A left of B, same y). */
data class PhoneLabelLayoutInput(
    val phoneAXPx: Float,
    val phoneBXPx: Float,
    val baselineYPx: Float,
    val labelAWidthPx: Float,
    val labelBWidthPx: Float,
    val labelHeightPx: Float,
    val canvasWidthPx: Float,
    val canvasHeightPx: Float,
    /** Clearance between a dot centre and its label. */
    val dotClearancePx: Float,
    /** Labels never come closer than this to the canvas edge. */
    val edgeMarginPx: Float,
)

data class PhoneLabelPositions(val labelA: LabelTopLeft, val labelB: LabelTopLeft, val stackedAboveAndBelow: Boolean)

/**
 * Places "this phone" / partner labels so they never overlap at a short
 * baseline: each goes outward from its own end of the baseline (A to the
 * left, B to the right), vertically centred on it. When the canvas edge
 * would push an outward label back over the dots or the other label, A
 * goes above its dot and B below instead. Both stay inside the canvas.
 */
fun placePhoneLabels(input: PhoneLabelLayoutInput): PhoneLabelPositions = with(input) {
    val centredY = clampY(baselineYPx - labelHeightPx / 2)
    val outwardAX = (phoneAXPx - dotClearancePx - labelAWidthPx).coerceAtLeast(edgeMarginPx)
    val outwardBX = (phoneBXPx + dotClearancePx).coerceAtMost(canvasWidthPx - edgeMarginPx - labelBWidthPx)
    val outwardAClear = outwardAX + labelAWidthPx <= phoneAXPx - dotClearancePx
    val outwardBClear = outwardBX >= phoneBXPx + dotClearancePx
    if (outwardAClear && outwardBClear) {
        return PhoneLabelPositions(LabelTopLeft(outwardAX, centredY), LabelTopLeft(outwardBX, centredY), stackedAboveAndBelow = false)
    }
    val aboveY = clampY(baselineYPx - dotClearancePx - labelHeightPx)
    val belowY = clampY(baselineYPx + dotClearancePx)
    PhoneLabelPositions(
        LabelTopLeft(clampX(phoneAXPx - labelAWidthPx / 2, labelAWidthPx), aboveY),
        LabelTopLeft(clampX(phoneBXPx - labelBWidthPx / 2, labelBWidthPx), belowY),
        stackedAboveAndBelow = true,
    )
}

private fun PhoneLabelLayoutInput.clampY(topPx: Float): Float =
    topPx.coerceIn(edgeMarginPx, (canvasHeightPx - edgeMarginPx - labelHeightPx).coerceAtLeast(edgeMarginPx))

private fun PhoneLabelLayoutInput.clampX(leftPx: Float, widthPx: Float): Float =
    leftPx.coerceIn(edgeMarginPx, (canvasWidthPx - edgeMarginPx - widthPx).coerceAtLeast(edgeMarginPx))
