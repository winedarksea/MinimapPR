package com.minimappr.field.ui.live

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The bird's name is what people look for: nothing of a phone may cover it. */
class LiveSceneLabelPlacementTest {
    private val bounds = LiveLabelPlacementBounds(canvasWidthPx = 700f, canvasHeightPx = 700f, dotClearancePx = 18f, edgeMarginPx = 8f)

    private fun bird(xPx: Float, yPx: Float, widthPx: Float = 170f) = LiveLabelRequest(xPx, yPx, widthPx, 34f)
    private fun phone(xPx: Float, yPx: Float, widthPx: Float = 130f) = LiveLabelRequest(xPx, yPx, widthPx, 32f)

    private fun dot(request: LiveLabelRequest) =
        PixelRect(request.anchorXPx - 14f, request.anchorYPx - 14f, request.anchorXPx + 14f, request.anchorYPx + 14f)

    private fun rects(requests: List<LiveLabelRequest>, placed: List<LiveLabelTopLeft>) =
        requests.zip(placed) { request, at -> PixelRect(at.xPx, at.yPx, at.xPx + request.widthPx, at.yPx + request.heightPx) }

    private fun assertBirdNamesAreClear(birds: List<LiveLabelRequest>, phones: List<LiveLabelRequest>, directionLabels: List<PixelRect> = emptyList()) {
        val placed = placeBirdAndPhoneLabels(birds, phones, directionLabels, bounds)
        val birdNames = rects(birds, placed.birds)
        val phoneNames = rects(phones, placed.phones)
        birdNames.forEachIndexed { index, name ->
            assertTrue(name.left >= 8f && name.right <= 692f && name.top >= 8f && name.bottom <= 692f, "inside the scene: $name")
            phones.forEach { assertFalse(name.overlaps(dot(it)), "bird $index $name is under the phone at ${it.anchorXPx}, ${it.anchorYPx}") }
            phoneNames.forEach { assertFalse(name.overlaps(it), "bird $index $name and phone name $it") }
            birds.forEach { assertFalse(name.overlaps(dot(it)), "bird $index $name covers a bird") }
            birdNames.drop(index + 1).forEach { assertFalse(name.overlaps(it), "two bird names") }
        }
        directionLabels.forEach { label -> phoneNames.forEach { assertFalse(label.overlaps(it), "a direction's name and phone name $it") } }
    }

    @Test
    fun aBirdAmongThreeClosePhonesKeepsItsName() {
        val phones = listOf(phone(330f, 360f), phone(385f, 355f), phone(355f, 315f))
        assertBirdNamesAreClear(listOf(bird(356f, 340f)), phones)
        assertBirdNamesAreClear(listOf(bird(356f, 340f), bird(370f, 330f)), phones)
    }

    @Test
    fun aBirdOnTopOfAPhoneKeepsItsName() = assertBirdNamesAreClear(listOf(bird(350f, 350f)), listOf(phone(350f, 350f), phone(352f, 380f), phone(350f, 318f)))

    @Test
    fun aBirdAtTheEdgeOrInACornerKeepsItsName() {
        for ((x, y) in listOf(5f to 350f, 695f to 350f, 350f to 5f, 350f to 695f, 4f to 4f, 696f to 4f, 4f to 696f, 696f to 696f)) {
            fun inward(value: Float, by: Float) = if (value < 350f) value + by else value - by
            assertBirdNamesAreClear(listOf(bird(x, y)), listOf(phone(inward(x, 30f), y), phone(x, inward(y, 30f)), phone(inward(x, 25f), inward(y, 25f))))
        }
    }

    @Test
    fun phoneNamesStayClearOfADirectionsName() =
        assertBirdNamesAreClear(emptyList(), listOf(phone(350f, 350f), phone(420f, 350f)), listOf(PixelRect(300f, 365f, 470f, 405f)))

    @Test
    fun aLoneBirdIsNamedJustBelowItsDot() {
        assertEquals(LiveLabelTopLeft(265f, 368f), placeBirdAndPhoneLabels(listOf(bird(350f, 350f)), emptyList(), emptyList(), bounds).birds.single())
    }
}
