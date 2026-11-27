package com.minimappr.field.capture

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertFailsWith

class Float32LittleEndianDecodingTest {
    private fun Float.littleEndianBytes(): List<Byte> {
        val bits = toRawBits()
        return (0 until 4).map { byteIndex -> ((bits shr (8 * byteIndex)) and 0xFF).toByte() }
    }

    @Test
    fun decodesLittleEndianFloat32IncludingSignAndExtremes() {
        val samples = floatArrayOf(0f, 1f, -1f, 0.123456f, -0.5f, Float.MIN_VALUE, 3.4e38f)
        val bytes = samples.flatMap { it.littleEndianBytes() }.toByteArray()
        assertContentEquals(samples, bytes.float32LittleEndianToFloatArray())
    }

    @Test
    fun aTruncatedBufferIsRefused() {
        assertFailsWith<IllegalArgumentException> { ByteArray(7).float32LittleEndianToFloatArray() }
    }
}
