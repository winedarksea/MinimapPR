package com.minimappr.field.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class FieldModelCatalogTest {
    @Test
    fun birdnetPinsMatchFetchBirdnetV3Script() {
        val files = FieldModelCatalog.birdnet.files.associateBy { it.fileName }
        val model = files.getValue("BirdNET+_V3.0_Global_12K_FP16_pruned.onnx")
        assertEquals(72_317_224, model.sizeBytes)
        assertEquals("feadeccc84feb021aeb9c51ec5288f6f5bd7065fe3773e2d48a69ea8a26b412a", model.sha256Hex)
        assertEquals("https://zenodo.org/api/records/24362980/files/BirdNET%2B_V3.0_Global_12K_FP16_pruned.onnx/content", model.downloadUrl)
        val labels = files.getValue("BirdNET+_V3.0_Global_12K_Labels.csv")
        assertEquals(8_007_144, labels.sizeBytes)
        assertEquals("88d976477fac81127ac8ac4c215c37749d0a6537944112ea606d321317cb7640", labels.sha256Hex)
        assertEquals("https://zenodo.org/api/records/24362980/files/BirdNET%2B_V3.0_Global_12K_Labels.csv/content", labels.downloadUrl)
    }

    @Test
    fun memberIdsMirrorTheServerRoutingSchemaAndStayUnique() {
        assertEquals(listOf("birdnet", "yamnet", "drone_head"), FieldModelCatalog.members.map { it.memberId })
    }

    @Test
    fun bundledMembersAreNotDownloadable() {
        (FieldModelCatalog.yamnet.files + FieldModelCatalog.droneHead.files).forEach { assertNull(it.downloadUrl, it.fileName) }
    }
}
