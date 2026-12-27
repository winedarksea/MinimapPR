package com.minimappr.field.ui.live

import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.ui.live.LiveTestPictures.SECOND_NS
import com.minimappr.field.ui.live.LiveTestPictures.bearing
import com.minimappr.field.ui.live.LiveTestPictures.call
import com.minimappr.field.ui.live.LiveTestPictures.entity
import com.minimappr.field.ui.live.LiveTestPictures.node
import com.minimappr.field.ui.live.LiveTestPictures.partnerId
import com.minimappr.field.ui.live.LiveTestPictures.picture
import com.minimappr.field.ui.live.LiveTestPictures.selfId
import com.minimappr.field.ui.live.LiveTestPictures.thirdId
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

private const val BASELINE_M = 6.0
private const val EITHER_SIDE = ", either side of the line"

/** Every phrase is held against where the sound really is, for sounds all around the phones and errors of up to two σ. */
class DirectionWordsAreTrueTest {
    private val configuration = LiveTestPictures.liveViewConfiguration

    private data class Place(val x: Double, val y: Double) {
        fun to(other: Place) = hypot(x - other.x, y - other.y)

        /** At this place, between the ways to [first] and [second]. */
        fun angleBetween(first: Place, second: Place): Double {
            val raw = abs(atan2(first.y - y, first.x - x) - atan2(second.y - y, second.x - x)) * 180 / PI
            return minOf(raw, 360 - raw)
        }
    }

    private val between = listOf(Place(2.0, 0.2), Place(0.5, 0.0), Place(3.0, 0.0), Place(3.4, -0.5), Place(5.5, 0.1), Place(3.0, 2.0))
    private val around = (0 until 360 step 5).flatMap { degrees ->
        listOf(0.7, 3.5, 12.0, 400.0).map { range -> Place(3 + range * cos(degrees * PI / 180), range * sin(degrees * PI / 180)) }
    }

    /** As `cone_from_tdoa` in minimappr-core does it: 2 σ of the cosine through acos, the larger side halved. */
    private fun measured(sound: Place, a: Place, b: Place, cosineSigma: Double, errorSigmas: Double): Pair<Double, Double> {
        val cosine = ((sound.to(a) - sound.to(b)) / a.to(b) + errorSigmas * cosineSigma).coerceIn(-1.0, 1.0)
        fun angleAt(offset: Double) = acos((cosine + offset * cosineSigma).coerceIn(-1.0, 1.0))
        return acos(cosine) to maxOf(angleAt(-2.0) - acos(cosine), acos(cosine) - angleAt(2.0)) / 2
    }

    private fun assertTrueOfPair(words: String, sound: Place, places: Map<String, Place>, context: String) {
        val names = places.keys.joinToString("|") { Regex.escape(it) }
        fun namesIn(pattern: String) = Regex(pattern.replace("X", "($names)")).matchEntire(words)?.groupValues?.drop(1)?.map(places::getValue)
        namesIn("nearer X than X$EITHER_SIDE")?.let { (near, far) -> return assertTrue(sound.to(near) < sound.to(far), context) }
        namesIn("roughly as near to X as to X$EITHER_SIDE")?.let { (one, other) ->
            return assertTrue(abs(sound.to(one) - sound.to(other)) <= 0.35 * one.to(other), context)
        }
        namesIn("at or beyond X, straight along the line from X")?.let { (near, far) ->
            assertTrue(far.angleBetween(near, sound) <= 10.0 + 1e-6, context)
            return assertTrue(sound.to(far) >= 0.98 * near.to(far), context)
        }
        // "Toward" and "away from" somebody must be so from where the reader stands.
        Regex("toward ($names).*").matchEntire(words)?.let { return assertTrue(Place(0.0, 0.0).angleBetween(places.getValue(it.groupValues[1]), sound) < 90, context) }
        Regex("away from ($names).*").matchEntire(words)?.let { return assertTrue(Place(0.0, 0.0).angleBetween(places.getValue(it.groupValues[1]), sound) > 90, context) }
        assertEquals("direction unclear", words, context)
    }

    private fun wordsForEverySound(picture: FieldSessionPicture, nodes: Map<UInt, Place>, places: Map<String, Place>): Set<String> {
        val seen = mutableSetOf<String>()
        val (one, other) = nodes.keys.toList()
        for ((nodeA, nodeB) in listOf(one to other, other to one)) for (sound in between + around) for (cosineSigma in listOf(0.002, 0.03, 0.1, 0.3)) for (error in listOf(-2.0, -1.0, 0.0, 1.0, 2.0)) {
            val (theta, sigma) = measured(sound, nodes.getValue(nodeA), nodes.getValue(nodeB), cosineSigma, error)
            val nearer = if (abs(cos(theta)) <= cosineSigma) null else if (theta < PI / 2) nodeB else nodeA
            val words = picture.coupleDirectionText(bearing(theta, nearer, null, sigmaRad = sigma, nodeA = nodeA, nodeB = nodeB), configuration).words
            assertTrueOfPair(words, sound, places, "\"$words\" for $sound, A=$nodeA, σcos=$cosineSigma, error $error σ")
            seen += words
        }
        return seen
    }

    @Test
    fun whatTwoPhonesSayIsTrueWhereverTheSoundIs() {
        val picture = picture(emptyList(), emptyList(), partnerDisplayName = "Sam's phone")
        val here = Place(0.0, 0.0)
        val sam = Place(BASELINE_M, 0.0)
        val seen = wordsForEverySound(picture, mapOf(selfId to here, partnerId to sam), mapOf("this phone" to here, "this one" to here, "Sam's phone" to sam))
        assertEquals(
            setOf(
                "nearer this phone than Sam's phone$EITHER_SIDE", "nearer Sam's phone than this one$EITHER_SIDE", "roughly as near to Sam's phone as to this one$EITHER_SIDE",
                "at or beyond Sam's phone, straight along the line from this one", "at or beyond this phone, straight along the line from Sam's phone", "direction unclear",
            ),
            seen,
        )
    }

    /** Two phones called the same, heard by a third: the numbers tell them apart. */
    @Test
    fun aPairOfOtherPhonesWithOneNameIsToldApart() {
        val picture = picture(
            emptyList(), emptyList(),
            nodes = listOf(node(selfId, true, 0.0, 5.0), node(thirdId, false, 6.0, 0.0, displayName = "Kim's phone"), node(partnerId, false, 0.0, 0.0, displayName = "Kim's phone")),
        )
        val first = Place(0.0, 0.0)
        val second = Place(BASELINE_M, 0.0)
        val seen = wordsForEverySound(picture, mapOf(partnerId to first, thirdId to second), mapOf("Kim's phone (1)" to first, "Kim's phone (2)" to second))
        assertTrue("nearer Kim's phone (2) than Kim's phone (1)$EITHER_SIDE" in seen, seen.toString())
        assertTrue("nearer Kim's phone (1) than Kim's phone (2)$EITHER_SIDE" in seen, seen.toString())
    }

    @Test
    fun aPositionIsTowardOrAwayFromAPhoneOnlyWhenEveryPlaceItCouldBeIs() {
        val phones = mapOf(selfId to Place(0.0, 0.0), partnerId to Place(20.0, 0.0), thirdId to Place(8.0, 15.0))
        val placeByName = mapOf("this phone" to selfId, "Sam's phone" to partnerId, "Pixel 3a" to thirdId).mapValues { phones.getValue(it.value) }
        val nodes = phones.map { (id, place) -> node(id, id == selfId, place.x, place.y, displayName = if (id == partnerId) "Sam's phone" else null) }
        var directionsSaid = 0
        for (x in -20..40 step 3) for (y in -20..35 step 3) for (sigma in listOf(0.1, 0.5, 2.0, 6.0)) {
            val shown = Place(x + 0.3, y + 0.4)
            val bird = entity(5u, shown.x, shown.y, relativeSigmaM = sigma, lastHeardSessionNs = 95 * SECOND_NS, positionCallId = 1u)
            val picture = picture(emptyList(), emptyList(), listOf(call(1u, 95 * SECOND_NS, 0.9f, listOf(selfId, partnerId), birdEntityIds = listOf(5u))), nodes = nodes, entities = listOf(bird))
            val scene = LiveTestPictures.sceneOf(picture, uncertainty = { sigma })
            // Too rough to be drawn as a position: nothing is said about one.
            val where = scene.positions.singleOrNull()?.let(scene::wherePositioned) ?: continue
            val way = where.wayFromNearestPhone ?: continue
            directionsSaid++
            val nearest = placeByName.getValue(where.nearestPhoneName)
            val named = placeByName.getValue(way.removePrefix("toward ").removePrefix("away from "))
            for (bearing in 0 until 360 step 15) {
                val real = Place(shown.x + 2 * sigma * cos(bearing * PI / 180), shown.y + 2 * sigma * sin(bearing * PI / 180))
                val angle = nearest.angleBetween(named, real)
                assertTrue(if (way.startsWith("toward")) angle <= 45.001 else angle >= 134.999, "\"$way\" from ${where.nearestPhoneName}, shown $shown, really $real")
            }
        }
        assertTrue(directionsSaid > 100, "said $directionsSaid times")
    }
}
