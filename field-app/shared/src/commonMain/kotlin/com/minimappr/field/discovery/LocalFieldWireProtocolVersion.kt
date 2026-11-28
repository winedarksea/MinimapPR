package com.minimappr.field.discovery

import com.minimappr.field.ffi.fieldProtocolVersion

/** This build's wire protocol, from the native library (the same constants its join gate compares). */
fun localFieldWireProtocolVersion(): FieldWireProtocolVersion =
    fieldProtocolVersion().let { FieldWireProtocolVersion(it.majorVersion.toInt(), it.minorVersion.toInt()) }
