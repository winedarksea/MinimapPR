package com.minimappr.field.ui.start

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull

class FieldAppRouteStackTest {
    @Test
    fun startsAtStartAndCannotPopTheRoot() {
        val stack = FieldAppRouteStack()
        assertEquals(FieldAppRoute.START, stack.top)
        assertFalse(stack.canPop)
        assertNull(stack.pop())
    }

    @Test
    fun pushThenPopReturnsToThePreviousRoute() {
        val stack = FieldAppRouteStack().push(FieldAppRoute.SETTINGS).push(FieldAppRoute.DEVELOPER_CHIRP_LAB)
        assertEquals(FieldAppRoute.DEVELOPER_CHIRP_LAB, stack.top)
        assertEquals(FieldAppRoute.SETTINGS, stack.pop()?.top)
        assertEquals(FieldAppRoute.START, stack.pop()?.pop()?.top)
    }

    @Test
    fun pushingTheTopRouteOrStartIsANoOp() {
        val join = FieldAppRouteStack().push(FieldAppRoute.JOIN)
        assertEquals(join, join.push(FieldAppRoute.JOIN))
        assertEquals(join, join.push(FieldAppRoute.START))
    }

    @Test
    fun startingARunDropsWhatIsChosenBeforeItButKeepsSettings() {
        val stack = FieldAppRouteStack(listOf(FieldAppRoute.START, FieldAppRoute.HOST, FieldAppRoute.SETTINGS))
        assertEquals(listOf(FieldAppRoute.START, FieldAppRoute.SETTINGS), stack.afterRunStarted().routes)
        assertEquals(listOf(FieldAppRoute.START), FieldAppRouteStack().push(FieldAppRoute.JOIN).afterRunStarted().routes)
        assertEquals(listOf(FieldAppRoute.START), FieldAppRouteStack().push(FieldAppRoute.SOUND_CHOICE).afterRunStarted().routes)
    }

    @Test
    fun savedStateRoundTripsAndForeignStateRestoresAsStart() {
        val stack = FieldAppRouteStack().push(FieldAppRoute.SETTINGS).push(FieldAppRoute.DEVELOPER_SYNC_STATUS)
        assertEquals(stack, FieldAppRouteStack.fromSavedState(stack.toSavedState()))
        assertEquals(FieldAppRouteStack(), FieldAppRouteStack.fromSavedState("START,NO_SUCH_ROUTE"))
        assertEquals(FieldAppRouteStack(), FieldAppRouteStack.fromSavedState("SETTINGS"))
    }

    @Test
    fun aStackMustBeRootedAtStart() {
        assertFailsWith<IllegalArgumentException> { FieldAppRouteStack(listOf(FieldAppRoute.JOIN)) }
    }
}
