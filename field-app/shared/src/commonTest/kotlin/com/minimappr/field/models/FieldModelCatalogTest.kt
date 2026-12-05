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
        assertEquals(listOf("birdnet", "yamnet", "drone_head", "birdnet_geomodel"), FieldModelCatalog.members.map { it.memberId })
    }

    @Test
    fun geomodelPinsMatchFetchBirdnetV3ScriptExtraction() {
        val files = FieldModelCatalog.birdnetGeomodel.files.associateBy { it.fileName }
        val model = files.getValue("BirdNET+_Geomodel_V3.0.5_Global_14K_FP16.onnx")
        assertEquals(7_729_898, model.sizeBytes)
        assertEquals("c42785b4fc984adb0e60ab76c8b01a5631d950092c62c568da4b954966d6d9d5", model.sha256Hex)
        val labels = files.getValue("BirdNET+_Geomodel_V3.0.5_Global_14K_Labels.txt")
        assertEquals(677_121, labels.sizeBytes)
        assertEquals("7997f12f1814741a681d317e3dbdc8eb1f6bee9410c277bd3ae8c393f300571b", labels.sha256Hex)
    }

    @Test
    fun bundledMembersAreNotDownloadable() {
        (FieldModelCatalog.yamnet.files + FieldModelCatalog.droneHead.files + FieldModelCatalog.birdnetGeomodel.files).forEach { assertNull(it.downloadUrl, it.fileName) }
    }
}
