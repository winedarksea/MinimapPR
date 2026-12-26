package com.minimappr.field.ui.start

import com.minimappr.field.models.FieldChainMemberModelManifest
import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileIntegrity
import com.minimappr.field.models.FieldModelFileSource
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.models.FieldModelFileStatus

/** Model states for the Start screen's tests. */
internal object StartModelFixtures {
    val ready = FieldModelFileState.Ready(FieldModelFileSource.DOWNLOADED, FieldModelFileIntegrity.SHA256_VERIFIED)

    fun memberState(manifest: FieldChainMemberModelManifest, state: FieldModelFileState) =
        FieldChainMemberModelState(manifest, manifest.files.map { FieldModelFileStatus(it, state, bytesUsedOnDevice = 0, deletableBytes = 0) })
}
