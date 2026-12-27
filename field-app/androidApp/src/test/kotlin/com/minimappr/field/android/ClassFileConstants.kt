package com.minimappr.field.android

import java.io.DataInputStream

private const val CLASS_FILE_HEADER_BYTES = 8

private class ConstantPool(classFile: ByteArray) {
    val utf8 = mutableMapOf<Int, String>()
    private val classNameIndex = mutableMapOf<Int, Int>()
    private val nameAndTypeNameIndex = mutableMapOf<Int, Int>()
    private val memberReferences = mutableListOf<Pair<Int, Int>>()

    init {
        val input = DataInputStream(classFile.inputStream())
        input.skipBytes(CLASS_FILE_HEADER_BYTES)
        val entryCount = input.readUnsignedShort()
        var index = 1
        while (index < entryCount) {
            // Tags and layouts: JVM specification, section 4.4.
            when (val tag = input.readUnsignedByte()) {
                1 -> utf8[index] = input.readUTF()
                3, 4, 17, 18 -> input.readInt()
                5, 6 -> { input.readLong(); index++ } // long and double take two entries
                7 -> classNameIndex[index] = input.readUnsignedShort()
                8, 16, 19, 20 -> input.readUnsignedShort()
                9, 10, 11 -> memberReferences += input.readUnsignedShort() to input.readUnsignedShort()
                12 -> { nameAndTypeNameIndex[index] = input.readUnsignedShort(); input.readUnsignedShort() }
                15 -> { input.readUnsignedByte(); input.readUnsignedShort() }
                else -> error("unknown constant pool tag $tag")
            }
            index++
        }
    }

    fun memberNamesOf(owners: Set<String>): List<String> = memberReferences
        .filter { (owner, _) -> utf8[classNameIndex[owner]] in owners }
        .map { (_, nameAndType) -> utf8.getValue(nameAndTypeNameIndex.getValue(nameAndType)) }
}

/** Methods and fields of [owners] (internal names) that a compiled class refers to. */
internal fun memberNamesReferencedBy(classFile: ByteArray, owners: Set<String>): List<String> = ConstantPool(classFile).memberNamesOf(owners)

internal fun utf8Constants(classFile: ByteArray): Collection<String> = ConstantPool(classFile).utf8.values
