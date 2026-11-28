package com.minimappr.field.settings

/**
 * Source of the default classifier-chain JSON. Wave 2 backs this with the
 * FFI `default_field_phone_classifier_chain_json()` so the phone and server
 * share one chain definition; the settings store never guesses a chain.
 */
fun interface FieldClassifierChainDefaults {
    fun defaultClassifierChainJson(): String
}
