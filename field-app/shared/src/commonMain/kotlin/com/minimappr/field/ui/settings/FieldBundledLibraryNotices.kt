package com.minimappr.field.ui.settings

/** Licences of third-party code shipped in the APK; each kind has its text in [FieldOpenSourceLicenceTexts]. */
enum class FieldOpenSourceLicenceKind(val displayName: String) {
    APACHE_2_0("Apache License 2.0"),
    MIT("MIT License"),
    MPL_2_0("Mozilla Public License 2.0"),
}

data class FieldBundledLibraryNotice(
    val libraryName: String,
    val copyrightNotice: String,
    val licenceKind: FieldOpenSourceLicenceKind,
    val sourceUrl: String,
)

/**
 * The About screen's third-party list. U1's packaging strips the
 * `META-INF/LICENSE*` / `NOTICE*` files from the APK, so this list plus the
 * licence texts are how the app meets Apache-2.0 §4(a) (give recipients a
 * copy of the licence) and MIT's notice condition. Keep it in step with
 * `gradle/libs.versions.toml` and `minimappr-ffi/Cargo.toml`.
 */
object FieldBundledLibraryNotices {
    val all: List<FieldBundledLibraryNotice> = listOf(
        FieldBundledLibraryNotice(
            "Kotlin standard library", "Copyright JetBrains s.r.o. and Kotlin Programming Language contributors",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://github.com/JetBrains/kotlin",
        ),
        FieldBundledLibraryNotice(
            "kotlinx.coroutines", "Copyright JetBrains s.r.o. and contributors",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://github.com/Kotlin/kotlinx.coroutines",
        ),
        FieldBundledLibraryNotice(
            "Compose Multiplatform", "Copyright JetBrains s.r.o. and respective authors and developers",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://github.com/JetBrains/compose-multiplatform",
        ),
        FieldBundledLibraryNotice(
            "AndroidX (Jetpack Compose, Activity, Core, DataStore, Lifecycle)", "Copyright The Android Open Source Project",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://android.googlesource.com/platform/frameworks/support",
        ),
        FieldBundledLibraryNotice(
            "Ktor", "Copyright JetBrains s.r.o. and contributors",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://github.com/ktorio/ktor",
        ),
        FieldBundledLibraryNotice(
            "OkHttp", "Copyright Square, Inc.",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://github.com/square/okhttp",
        ),
        FieldBundledLibraryNotice(
            "Okio", "Copyright Square, Inc.",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://github.com/square/okio",
        ),
        // JNA is dual-licensed (LGPL-2.1 or Apache-2.0); the app uses it under Apache-2.0.
        FieldBundledLibraryNotice(
            "Java Native Access (JNA)", "Copyright Timothy Wall and JNA contributors",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://github.com/java-native-access/jna",
        ),
        FieldBundledLibraryNotice(
            "ONNX Runtime", "Copyright (c) Microsoft Corporation",
            FieldOpenSourceLicenceKind.MIT, "https://github.com/microsoft/onnxruntime",
        ),
        FieldBundledLibraryNotice(
            "UniFFI runtime", "Copyright Mozilla Foundation and UniFFI contributors",
            FieldOpenSourceLicenceKind.MPL_2_0, "https://github.com/mozilla/uniffi-rs",
        ),
        // serde, serde_json, rand_core and the other Rust crates in libminimappr_ffi.so are MIT OR Apache-2.0.
        FieldBundledLibraryNotice(
            "Rust crates in the native core (serde, serde_json, rand_core and dependencies)", "Copyright their respective authors",
            FieldOpenSourceLicenceKind.APACHE_2_0, "https://crates.io",
        ),
    )
}
