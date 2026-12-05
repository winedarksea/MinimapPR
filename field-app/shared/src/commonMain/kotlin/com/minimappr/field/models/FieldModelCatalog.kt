package com.minimappr.field.models

/**
 * Chain member ids. They mirror the server's routing schema member ids in
 * `minimappr/classifiers/routing.py` (`birdnet`, `yamnet`, `drone_head`) so a
 * chain JSON shared with the server names the same members on the phone.
 */
object FieldModelMemberIds {
    const val BIRDNET = "birdnet"
    const val YAMNET = "yamnet"
    const val DRONE_HEAD = "drone_head"

    /** Not a chain member: the range model behind the regional "unusual here" flag (no classifier model id). */
    const val BIRDNET_GEOMODEL = "birdnet_geomodel"
}

/**
 * The phone's model manifest: the single place model pins live.
 *
 * BirdNET pins are copied exactly from `scripts/fetch_birdnet_v3.py`
 * (Zenodo record 24362980, fetched 2026-11-21); the URLs are that script's
 * `ZENODO_FILE_URL_TEMPLATE` with the name percent-encoded as `urllib.request.quote` does.
 *
 * YAMNet and the drone head are bundled APK assets produced by phase M2.
 * Their file names and pins are INTEGRATION PLACEHOLDERS: integration
 * replaces the `null` size/SHA-256 below with the exported files' values.
 * Until then a bundled copy resolves as [FieldModelFileIntegrity.UNPINNED_PRESENT].
 */
object FieldModelCatalog {
    private const val ZENODO_BIRDNET_V3_FILE_URL_PREFIX = "https://zenodo.org/api/records/24362980/files/"
    private const val ZENODO_FILE_URL_SUFFIX = "/content"

    const val BIRDNET_MODEL_FILE_NAME = "BirdNET+_V3.0_Global_12K_FP16_pruned.onnx"
    const val BIRDNET_LABELS_FILE_NAME = "BirdNET+_V3.0_Global_12K_Labels.csv"

    /** Bundled in the APK (androidApp assets/models/<member>/); produced by scripts/export_yamnet_onnx.py. */
    const val YAMNET_MODEL_FILE_NAME = "yamnet.onnx"
    const val YAMNET_CLASS_MAP_FILE_NAME = "yamnet_class_map.csv"

    /** Same bytes as the server's `data/models/drone_head.onnx` (+ its label/metadata sidecar). */
    const val DRONE_HEAD_MODEL_FILE_NAME = "drone_head.onnx"
    const val DRONE_HEAD_METADATA_FILE_NAME = "drone_head.metadata.json"

    /**
     * BirdNET+ Geomodel V3.0.5, bundled (androidApp assets/models/birdnet_geomodel/).
     * Zenodo only serves it inside a 111 MB zip, so there is no per-file
     * download; `scripts/fetch_birdnet_v3.py --include-geomodel` extracts
     * these pinned members.
     */
    const val BIRDNET_GEOMODEL_MODEL_FILE_NAME = "BirdNET+_Geomodel_V3.0.5_Global_14K_FP16.onnx"
    const val BIRDNET_GEOMODEL_LABELS_FILE_NAME = "BirdNET+_Geomodel_V3.0.5_Global_14K_Labels.txt"

    // Pins for the bundled files (bytes, lowercase hex SHA-256); see docs/field_mode_progress/app_usable_m2.md.
    private val YAMNET_MODEL_SIZE_BYTES: Long? = 16_052_327L
    private val YAMNET_MODEL_SHA256_HEX: String? = "399b8ed4d022f0f92889573512aaab296ce53713943dfeab4651e710fea6e245"
    private val YAMNET_CLASS_MAP_SIZE_BYTES: Long? = 13_574L
    private val YAMNET_CLASS_MAP_SHA256_HEX: String? = "b03d48f9ebe23f69ea825193de7e736934086a12410f0af47babe897b78bc0d3"
    private val DRONE_HEAD_MODEL_SIZE_BYTES: Long? = 139_214L
    private val DRONE_HEAD_MODEL_SHA256_HEX: String? = "efafe63e237b89d63041fdfa7b25fe5616cccf10f38f4e229bd461c064e73664"
    private val DRONE_HEAD_METADATA_SIZE_BYTES: Long? = 1_912L
    private val DRONE_HEAD_METADATA_SHA256_HEX: String? = "271baeccaea2c46a89aaada766c4b2de97c4b272466249c09d075b6b1cff0950"

    private fun zenodoBirdnetFileUrl(percentEncodedFileName: String): String =
        ZENODO_BIRDNET_V3_FILE_URL_PREFIX + percentEncodedFileName + ZENODO_FILE_URL_SUFFIX

    val birdnet = FieldChainMemberModelManifest(
        memberId = FieldModelMemberIds.BIRDNET,
        displayName = "Bird species (BirdNET+ V3.0)",
        files = listOf(
            FieldModelManifestFile(
                fileName = BIRDNET_MODEL_FILE_NAME,
                sizeBytes = 72_317_224,
                sha256Hex = "feadeccc84feb021aeb9c51ec5288f6f5bd7065fe3773e2d48a69ea8a26b412a",
                downloadUrl = zenodoBirdnetFileUrl("BirdNET%2B_V3.0_Global_12K_FP16_pruned.onnx"),
            ),
            FieldModelManifestFile(
                fileName = BIRDNET_LABELS_FILE_NAME,
                sizeBytes = 8_007_144,
                sha256Hex = "88d976477fac81127ac8ac4c215c37749d0a6537944112ea606d321317cb7640",
                downloadUrl = zenodoBirdnetFileUrl("BirdNET%2B_V3.0_Global_12K_Labels.csv"),
            ),
        ),
        licence = FieldModelLicence(
            licenceName = "Apache-2.0",
            attribution = "BirdNET+ V3.0 model files, K. Lisa Yang Center for Conservation Bioacoustics (Cornell Lab of Ornithology) " +
                "and Chemnitz University of Technology. Zenodo, doi:10.5281/zenodo.24362980.",
            distributionCaveat = "ACCEPTABLE_USE.txt asks derived apps not to use BirdNET branding and not to be used for covert " +
                "surveillance of people (guidance, not a licence term).",
        ),
    )

    val yamnet = FieldChainMemberModelManifest(
        memberId = FieldModelMemberIds.YAMNET,
        displayName = "Sound events (YAMNet)",
        files = listOf(
            FieldModelManifestFile(YAMNET_MODEL_FILE_NAME, YAMNET_MODEL_SIZE_BYTES, YAMNET_MODEL_SHA256_HEX, downloadUrl = null),
            FieldModelManifestFile(YAMNET_CLASS_MAP_FILE_NAME, YAMNET_CLASS_MAP_SIZE_BYTES, YAMNET_CLASS_MAP_SHA256_HEX, downloadUrl = null),
        ),
        licence = FieldModelLicence(
            licenceName = "Apache-2.0",
            attribution = "YAMNet, Google (TensorFlow Models / TF Hub), converted to ONNX for this app.",
            distributionCaveat = null,
        ),
    )

    val droneHead = FieldChainMemberModelManifest(
        memberId = FieldModelMemberIds.DRONE_HEAD,
        displayName = "Drone detection head",
        files = listOf(
            FieldModelManifestFile(DRONE_HEAD_MODEL_FILE_NAME, DRONE_HEAD_MODEL_SIZE_BYTES, DRONE_HEAD_MODEL_SHA256_HEX, downloadUrl = null),
            FieldModelManifestFile(DRONE_HEAD_METADATA_FILE_NAME, DRONE_HEAD_METADATA_SIZE_BYTES, DRONE_HEAD_METADATA_SHA256_HEX, downloadUrl = null),
        ),
        licence = FieldModelLicence(
            licenceName = "MinimapPR project model",
            attribution = "Drone head trained on YAMNet embeddings by the MinimapPR project.",
            distributionCaveat = "Training-data licence (HF geronimobasso/drone-audio-detection-samples) is not recorded; " +
                "check before distributing.",
        ),
    )

    val birdnetGeomodel = FieldChainMemberModelManifest(
        memberId = FieldModelMemberIds.BIRDNET_GEOMODEL,
        displayName = "Bird range model (BirdNET+ Geomodel V3.0.5)",
        files = listOf(
            FieldModelManifestFile(
                BIRDNET_GEOMODEL_MODEL_FILE_NAME,
                7_729_898L,
                "c42785b4fc984adb0e60ab76c8b01a5631d950092c62c568da4b954966d6d9d5",
                downloadUrl = null,
            ),
            FieldModelManifestFile(
                BIRDNET_GEOMODEL_LABELS_FILE_NAME,
                677_121L,
                "7997f12f1814741a681d317e3dbdc8eb1f6bee9410c277bd3ae8c393f300571b",
                downloadUrl = null,
            ),
        ),
        licence = FieldModelLicence(
            licenceName = "Apache-2.0",
            attribution = "BirdNET+ Geomodel V3.0.5, K. Lisa Yang Center for Conservation Bioacoustics (Cornell Lab of Ornithology) " +
                "and Chemnitz University of Technology. Zenodo, doi:10.5281/zenodo.24362980.",
            distributionCaveat = null,
        ),
    )

    /** Chain members, then the range model (store-managed like them, but never in a classifier chain). */
    val members: List<FieldChainMemberModelManifest> = listOf(birdnet, yamnet, droneHead, birdnetGeomodel)
}
