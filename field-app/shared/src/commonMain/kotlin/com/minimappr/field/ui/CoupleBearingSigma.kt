package com.minimappr.field.ui

import com.minimappr.field.FieldLiveViewConfiguration
import com.minimappr.field.ffi.FieldPictureCoupleBearing
import kotlin.math.PI

private const val RADIANS_PER_DEGREE = PI / 180.0

/** σ above [FieldLiveViewConfiguration.largeBearingSigmaDegrees]: shown as "direction unclear", no wedge. */
fun FieldPictureCoupleBearing.hasLargeSigma(configuration: FieldLiveViewConfiguration): Boolean =
    coneSigmaRad > configuration.largeBearingSigmaDegrees * RADIANS_PER_DEGREE
