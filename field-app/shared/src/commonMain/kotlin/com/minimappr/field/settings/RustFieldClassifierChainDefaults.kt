package com.minimappr.field.settings

import com.minimappr.field.ffi.defaultFieldPhoneClassifierChainJson

/** The shared schema's default phone chain, straight from Rust (BirdNET on, drone detection off). */
object RustFieldClassifierChainDefaults : FieldClassifierChainDefaults {
    override fun defaultClassifierChainJson(): String = defaultFieldPhoneClassifierChainJson()
}
