package com.minimappr.field

/** Android location → mesh GNSS fixes and the regional species check. */
data class FieldLocationConfiguration(
    /** Fused-provider update cadence while a run is active. A still phone needs few fixes. */
    val updateIntervalMilliseconds: Long = 30_000,
    /** Updates closer than this to the last one are not delivered. */
    val updateMinimumDistanceMeters: Float = 10f,
    /**
     * Only fixes at least this accurate reach the mesh layout anchor (host
     * `gps_fixes`): an approximate (~2 km) fix would drag the map anchor.
     * Every fix still feeds the regional check.
     */
    val meshGnssMaximumHorizontalAccuracyMeters: Float = 30f,
)

/** Flagging species the BirdNET+ geomodel says are unlikely in the session region, and holding back weak reports of them. */
data class FieldRegionalLikelihoodConfiguration(
    /**
     * Occurrence below this is UNLIKELY. BirdNET's own location-filter
     * default; at 44.987,-93.258 in weeks 45/48 the nearest likely bird
     * (Carolina Wren, 0.63-0.71) is 20x above it, the out-of-range ones are below 0.001
     * (docs/field_mode_progress/birdnet_v3.md "Geomodel V3.0.5").
     */
    val unlikelyOccurrenceThreshold: Float = 0.03f,
    /**
     * A BirdNET label below [unlikelyOccurrenceThreshold] still reports at
     * this score or above (shown as unusual): vagrants happen, but an
     * out-of-range label must clear far more than the 0.25 report floor.
     */
    val unusualSpeciesReportScore: Float = 0.7f,
    /** How often a run re-reads the date for a BirdNET week rollover (weeks change at most daily). */
    val weekRecheckIntervalMilliseconds: Long = 3_600_000,
    /** Never flagged: non-animal classes (the geomodel has no entry; listed so intent is explicit). */
    val exemptTaxonGroups: Set<String> = setOf("Anthropogenic", "Geophony", "Music"),
    /** Never flagged: present wherever people are, whatever the model says. */
    val exemptScientificNames: Set<String> = setOf("Homo sapiens", "Canis familiaris"),
)
