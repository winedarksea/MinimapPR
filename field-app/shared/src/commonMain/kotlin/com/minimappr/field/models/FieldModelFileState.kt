package com.minimappr.field.models

/** Where a ready model file came from, in resolution order. */
enum class FieldModelFileSource(val userDeletable: Boolean) {
    /** Shipped inside the APK (extracted once to app storage so ONNX Runtime can open a path). */
    BUNDLED_ASSET(userDeletable = false),

    /** Fetched by the in-app download; the only source the user can delete. */
    DOWNLOADED(userDeletable = true),

    /** Copied in by `adb push` (field-app/scripts/push_birdnet_model.sh); managed outside the app. */
    EXTERNALLY_PUSHED(userDeletable = false),
}

/** How strongly a ready file is known to be the pinned one. */
enum class FieldModelFileIntegrity {
    /** Size and SHA-256 match the manifest pin. */
    SHA256_VERIFIED,

    /** The manifest has no pin yet (bundled models before integration fills them); presence only. */
    UNPINNED_PRESENT,
}

/** Per-file (and aggregated per-member) model state shown in Settings. */
sealed interface FieldModelFileState {
    data object Missing : FieldModelFileState

    /**
     * [totalBytes] is null while the server has not reported a length.
     * [waitingFor] is set while the download is queued or paused (for example
     * waiting for an unmetered network), so the UI can say why it is not moving.
     */
    data class Downloading(val bytesSoFar: Long, val totalBytes: Long?, val waitingFor: String? = null) : FieldModelFileState

    data object Verifying : FieldModelFileState

    data class Ready(val source: FieldModelFileSource, val integrity: FieldModelFileIntegrity) : FieldModelFileState

    data class Failed(val reason: String) : FieldModelFileState
}
