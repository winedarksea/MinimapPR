package com.minimappr.field.ui

import com.minimappr.field.ffi.FieldSessionPicture

/**
 * "this phone" for self, else the member's user-set name, else its tidied
 * platform name, else "partner". The one place the UI names a phone (Live
 * header, scene labels, species cards, bearing wording, notification).
 * Other phones that share a name are numbered in node id order: "Pixel 7a (2)".
 */
fun FieldSessionPicture.phoneName(nodeId: UInt): String {
    if (nodeId == ownNodeId) return "this phone"
    val name = unnumberedPhoneName(nodeId)
    val sameName = nodes.map { it.nodeId }.filter { it != ownNodeId && unnumberedPhoneName(it) == name }.distinct().sorted()
    return if (sameName.size > 1 && nodeId in sameName) "$name (${sameName.indexOf(nodeId) + 1})" else name
}

private fun FieldSessionPicture.unnumberedPhoneName(nodeId: UInt): String {
    val node = nodes.firstOrNull { it.nodeId == nodeId }
    val userSetName = node?.displayName?.takeIf { it.isNotBlank() }
    return when {
        userSetName != null -> userSetName
        node != null && node.platformName.isNotBlank() -> displayPhoneModel(node.platformName)
        else -> "partner"
    }
}

/**
 * `platform_name` is the lowercased, underscored Build.MODEL (it keys the
 * per-model config tables, so it stays as is on the wire). For display:
 * "pixel_7a" → "Pixel 7a", "sm-a037f" → "SM-A037F" (dashed part numbers
 * are upper case by convention).
 */
internal fun displayPhoneModel(platformName: String): String =
    platformName.split('_').filter { it.isNotEmpty() }.joinToString(" ") { word ->
        if ('-' in word) word.uppercase() else word.replaceFirstChar { it.uppercase() }
    }
