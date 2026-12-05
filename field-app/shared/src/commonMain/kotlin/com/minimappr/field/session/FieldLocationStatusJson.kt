package com.minimappr.field.session

import com.minimappr.field.json.JsonObjectBuilder
import com.minimappr.field.location.FieldLocationStatus

private const val MILLISECONDS_PER_SECOND = 1_000.0

/** `SYNC_STATUS.shell.location`: what the run knows about position and whether the mesh got it. */
fun JsonObjectBuilder.locationStatusJson(status: FieldLocationStatus, nowUtcMilliseconds: Long) {
    val fix = status.latestFix
    put("source", status.source)
    put("permission_granted", status.permissionGranted)
    put("accuracy_m", fix?.horizontalAccuracyMeters)
    put("age_s", fix?.let { (nowUtcMilliseconds - it.utcTimeMilliseconds) / MILLISECONDS_PER_SECOND })
    put("approximate", fix?.isApproximate)
    put("forwarded_to_mesh", status.forwardedToMesh)
}
